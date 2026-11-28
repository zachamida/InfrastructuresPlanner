""" Infra Planner ########################################################################################################

    Infra Planner is a custom Gymnasium environment to plan interventions on infrastructure.
    Developed by: Zachary Hamida
    Webpage: https://zachamida.github.io

    Analysis levels (``infra_lvl``):
        0 : element level   - action space Discrete(5) (0: do nothing, 1-3: maintenance, 4: replace)
        1 : category level  - action space Box(0, 1, (1,)) goal (condition improvement / 75)
        2 : bridge level    - action space Box(0, 1, (1,)) goal (condition improvement / 75)
    With ``discrete_actions=True`` every level uses Discrete(2) (0: do nothing, 1: let the expert decide).

    Episodes are truncated (``truncated=True``) after ``total_years`` years; the environment never
    terminates on its own.
"""
import copy
import os

import gymnasium as gym
import numpy as np
import scipy.io as sio
import scipy.linalg as sp
from gymnasium import spaces

from InfrastructuresPlanner.envs.decision_makers import decision_maker
from InfrastructuresPlanner.envs.utils import (MixtureEstimate, RegressionModel, SpaceTransformation,
                                               StateConstraints)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CATEGORY_NAMES = ["Beams", "Front Wall", "Slabs", "Guardrail", "Wing Wall", "Pavement"]
_FIXED_SEED_VALUE = 1


class InfraPlannerEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, fixed_seed=False, infra_lvl=0, *, discrete_actions=False, include_budget=False,
                 deterministic_model=False, selected_cat=0, fixed_start=False, total_years=100,
                 extended_obs=False, pretrained_agents=False, render_mode=None):
        """
        Args:
            fixed_seed: if True, every ``reset()`` without an explicit seed replays the same episode.
            infra_lvl: 0 element, 1 structural category, 2 bridge.
            discrete_actions: binary action space (0: no intervention, 1: expert decides the intervention).
            include_budget: append [bridge priority, available budget] to the observation and penalise
                interventions when the budget is exhausted.
            deterministic_model: observe the true state instead of the Kalman-filter estimate.
            selected_cat: structural category simulated at the element level (see ``CATEGORY_NAMES``).
            fixed_start: start every episode from the same (deterministic) initial deterioration state.
            total_years: episode horizon in years.
            extended_obs: (element level only) append [condition std, years since last intervention,
                years remaining] to the observation.
            pretrained_agents: use the pre-trained element-level agents (requires PyTorch) instead of the
                rule-based experts inside the category/bridge hierarchy.
            render_mode: None, "human" or "rgb_array".
        """
        if infra_lvl not in (0, 1, 2):
            raise ValueError(f"infra_lvl must be 0 (element), 1 (category) or 2 (bridge), got {infra_lvl}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}, got {render_mode}")
        if extended_obs and infra_lvl != 0:
            raise ValueError("extended_obs is only available at the element level (infra_lvl=0)")
        if not 0 <= selected_cat < len(CATEGORY_NAMES):
            raise ValueError(f"selected_cat must be in [0, {len(CATEGORY_NAMES) - 1}]")

        self.infra_lvl = infra_lvl
        self.element_lvl = int(infra_lvl == 0)
        self.category_lvl = int(infra_lvl == 1)
        self.bridge_lvl = int(infra_lvl == 2)

        self.fixed_seed = bool(fixed_seed)
        self.discrete_actions = int(bool(discrete_actions))
        self.include_budget = int(bool(include_budget))
        self.deterministic_model = int(bool(deterministic_model))
        self.selected_cat = selected_cat
        self.fixed_start = bool(fixed_start)
        self.total_years = int(total_years)
        self.extended_obs = bool(extended_obs)
        self.pretrained_agents = bool(pretrained_agents)
        self.render_mode = render_mode

        self.dt = 1
        self.max_budget = 10
        self.min_budget = 0.5

        self._init_constants()

        # external data
        self.CDF = sio.loadmat(os.path.join(DATA_DIR, 'service_life.mat'))
        self.pretrained_ssm = sio.loadmat(os.path.join(DATA_DIR, 'Pretrained_SSMKR.mat'))
        self.RegModel = RegressionModel()

        # process noise of the kinematic model, one per structural category
        dt = self.dt
        Q_shape = np.array([[(dt ** 5) / 20, (dt ** 4) / 8, (dt ** 3) / 6],
                            [(dt ** 4) / 8, (dt ** 3) / 3, (dt ** 2) / 2],
                            [(dt ** 3) / 6, (dt ** 2) / 2, dt]])
        self.Q_cat = [self.pretrained_ssm['AllElemParams'][j][1][0, 0] ** 2 * Q_shape
                      for j in range(len(CATEGORY_NAMES))]
        self.Q_chol_cat = [np.linalg.cholesky(Q) for Q in self.Q_cat]

        # transformation function between the original and transformed condition space
        self.n_tr = 4
        self.ST = SpaceTransformation(self.n_tr, self.max_cond_original, self.min_cond)
        self.ME = MixtureEstimate()

        # decision makers (experts or pre-trained agents)
        DM = decision_maker(self.int_Ex, self.include_budget, self.shutdown_cond, self.discrete_actions,
                            self.b_min_functional_state, pretrained_agents=self.pretrained_agents)
        self.DM = DM
        self.agent_element_discrete = DM.agent_element_lvl_discrete
        self.agent_high_discrete = DM.agent_high_lvl_discrete
        self.agent_one_element = DM.agent_one_element_lvl
        self.agent_element = DM.agent_element_lvl
        self.agent_category = DM.agent_high_lvl
        self.agent_bridge = DM.agent_high_lvl_bridge

        # spaces
        if self.discrete_actions:
            self.action_space = spaces.Discrete(2)
        elif self.element_lvl:
            self.action_space = spaces.Discrete(5)
        else:
            self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

        # [condition, speed] + level specific entries
        low, high = [0.0, -20.0], [100.0, 0.0]
        if self.element_lvl and self.extended_obs:
            # condition std | years since last intervention | years remaining
            low += [0.0, 0.0, 0.0]
            high += [100.0, float(self.total_years), float(self.total_years)]
        elif self.category_lvl or self.bridge_lvl:
            low += [0.0]        # variability
            high += [100.0]
        if self.include_budget:
            low += [0.0, -np.inf]       # bridge priority | available budget
            high += [1.0, np.inf]
        self.observation_space = spaces.Box(np.array(low, dtype=np.float32), np.array(high, dtype=np.float32),
                                            dtype=np.float32)
        self.current_year = None
        self._fig = None

    def _init_constants(self):
        # network props: Network[bridge #1(Category #1(#Elements), ...), bridge #2(...)]
        # Beams | Front Wall | Slabs | Guardrail | Wing Wall | Pavement
        self.net_data = np.array([
            [[2], [2], [3], [2], [4], [3]],
            [[2], [2], [2], [2], [2], [2]],
        ])
        self.num_c = [len(listElem) for listElem in self.net_data]  # structural categories
        self.num_b = self.net_data.shape[0]                         # number of bridges
        self.num_e = self.net_data                                  # number of structural elements

        self.max_cond_original = np.array(100)  # fixed max health condition u_t
        self.max_cond_decay = 0.999             # decay factor for max health condition
        self.min_cond = np.array(25)            # fixed min health condition
        self.b_min_functional_state = [85, 15]  # min. acceptable functional state [condition, variability]

        # kinematic model
        self.F = np.array([1, 0, 0])
        self.A = np.array([[1, self.dt, (self.dt ** 2) / 2], [0, 1, self.dt], [0, 0, 1]])
        self.Fm = np.append(self.F, np.zeros([1, 3]))

        # budget model: [available budget, cost, income]; budget_{t+1} = budget_t + cost_t + income_t
        self.A_budget = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        self.init_var = np.array([3 ** 2, 0.1 ** 2, 0.005 ** 2, 1, 1, 1])

        # interventions for Beams | Front Wall | Slabs | Guardrail | Wing Wall | Pavement
        self.int_Ex = np.array([[[0.5, 0.169, 1e-2], [8.023, 0.189, 1e-2], [18.117, 0.179, 1e-2]],
                                [[0.1, 0.169, 1e-2], [18.407, 0.199, 1e-3], [21.28, 0.495, 1e-4]],
                                [[1.894, 0.532, 3.1e-4], [11.358, 0.4, 1e-4], [20.632, 0.802, 0.004]],
                                [[0.2, 0.169, 1e-2], [9.354, 0.499, 1e-4], [13.683, 0.054, 1e-4]],
                                [[0.3, 0.169, 1e-2], [8.023, 0.189, 1e-2], [18.663, 0.263, 1e-4]],
                                [[8.023, 0.189, 1e-2], [20.933, 0.187, 2e-2], [27.071, 0.505, 2e-2]]])
        self.int_var = np.array([[[8.28e-05, 2.65e-07, -5.29e-08],
                                  [2.65e-07, 0.00030, 1.75e-05],
                                  [-5.29e-08, 1.75e-05, 0.00012]],
                                 [[0.37, 0.00087, -8.52e-05],
                                  [0.00087, 0.0048, 2.62e-05],
                                  [-8.52e-05, 2.62e-05, 0.00013]],
                                 [[0.18, 0.00027, -0.0017],
                                  [0.00027, 0.00029, 1.45e-05],
                                  [-0.0018, 1.45e-05, 0.00052]]])
        # interventions true state
        self.int_true_var = np.array([[10 ** -8, 0.05 ** 2, 10 ** -10],
                                      [2 ** 2, 0.1 ** 2, 10 ** -8],
                                      [4 ** 2, 0.15 ** 2, 10 ** -8]])
        self.int_true = np.array([[[0.5, 0.2, 1e-2], [7.5, 0.3, 1e-2], [18.75, 0.4, 1e-2]],
                                  [[0.1, 0.2, 1e-2], [19, 0.2, 1e-3], [20.5, 0.4, 1e-4]],
                                  [[1, 0.5, 3.1e-4], [12, 0.4, 1e-4], [20, 0.8, 0.004]],
                                  [[0.25, 0.169, 1e-2], [9.0, 0.5, 1e-4], [14.0, 0.1, 1e-4]],
                                  [[0.25, 0.18, 1e-2], [8, 0.17, 1e-2], [17, 0.27, 1e-4]],
                                  [[8, 0.19, 1e-2], [20, 0.18, 2e-2], [28, 0.50, 2e-2]]])
        self.int_Q = np.square(np.array([np.diag([1.39, 0.01, 0.045] * 2),
                                         np.diag([3.533, 0.0747, 0.047] * 2),
                                         np.diag([3.768, 0.0227, 0.0499] * 2)]))

        # actions
        self.actions = np.array([0, 1, 2, 3, 4])
        self.actionCardinality = self.actions.shape[0]

        # rewards
        self.shutdown_cond = 35
        self.shutdown_speed = -2
        self.functional_cond = 70
        # critical [condition, speed] per category: Beams | Front Wall | Slabs | Guardrail | Wing Wall | Pavement
        self.critical_state = [[50, -1.8], [50, -1.8], [50, -1.8], [45, -1.8], [45, -1.8], [45, -1.8]]
        self.action_costs = np.array([[0, -0.025, -0.075, -0.15, -0.40], [0, -0.075, -0.2, -0.3, -0.45],
                                      [0, -0.2, -0.3, -0.45, -0.50], [0, -0.01, -0.05, -0.075, -0.1],
                                      [0, -0.07, -0.15, -0.3, -0.50], [0, -0.15, -0.35, -0.45, -1]])
        self.action_costs_fixed = np.array([[0, -0.1, -0.8, -0.8, -2], [0, -0.2, -0.5, -0.8, -2],
                                            [0, -0.3, -0.6, -0.8, -2], [0, -0.05, -0.15, -0.2, -0.4],
                                            [0, -0.2, -0.5, -0.9, -2.5], [0, -0.5, -0.5, -0.7, -1.5]])
        self.action_costs_const = np.array([350, 200, 100, 100, 100, 100])

        # structural attributes [material, age, latitude] used by the speed regression model
        self.material_ind = [8, 5, 1, 3, 6, 3]
        self.struc_age = 50
        self.struc_latitude = 48.7664

    @property
    def Q(self):
        """Process noise covariance of the current structural category."""
        return self.Q_cat[self.cc]

    @property
    def element_critical_cond(self):
        return self.critical_state[self.cc][0]

    @property
    def element_critical_speed(self):
        return self.critical_state[self.cc][1]

    """ Reset ########################################################################################################"""

    def reset(self, *, seed=None, options=None):
        if seed is None and self.fixed_seed:
            seed = _FIXED_SEED_VALUE
        super().reset(seed=seed)
        rng = self.np_random

        if self.fixed_start:
            self.starting_state = np.array([[75, -0.15, -0.005], [0.001 ** 2, 0.0001 ** 2, 0.00001 ** 2]])
        else:
            self.starting_state = np.array([[rng.integers(35, 90), rng.uniform(-1.5, -0.15), -0.005],
                                            [10 ** 2, 0.05 ** 2, 0.001 ** 2]])

        self.budget = rng.uniform(self.min_budget, self.max_budget)
        self.initial_state = np.zeros([self.num_b, np.max(self.num_c), np.max(self.num_e), 3])

        # indicators
        self.cb = 0  # current bridge
        self.cc = self.selected_cat if self.element_lvl else 0  # current structural category
        self.ci = 0  # current structural element
        self.ec = 0  # element index tracker

        # inspection data
        self.max_cond = np.array(100)   # dynamic max health condition u_t
        self.y = np.nan * np.zeros([self.num_c[self.cb], np.max(self.num_e[self.cb, :, 0])])
        self.inspection_frq = rng.integers(3, 4, self.num_b)
        self.inspector_std = np.c_[np.arange(0, 223), rng.uniform(1, 6, 223)]   # inspector ID | error std.
        self.inspector = np.nan

        # budget
        self.x_budget = np.array([0.0, 0.0, 0.0])
        self.bridge_priority = rng.uniform(0.1, 0.3)
        self.fund_priority = rng.random(self.total_years + 1)

        self.x_init = self.starting_state
        self.SC = StateConstraints()

        # true states
        self.c_cs = np.empty((self.num_b, np.max(self.num_c), 3))
        self.b_cs = np.empty((self.num_b, 3))
        # estimated states
        self.c_Ex = np.empty((self.num_b, np.max(self.num_c), 3))
        self.c_Var = np.empty((self.num_b, np.max(self.num_c), 3, 3))
        self.b_Ex = np.empty((self.num_b, 3))
        self.b_Var = np.empty((self.num_b, 3, 3))

        self.current_year = 0
        self.Am = sp.block_diag(self.A, np.eye(3))

        # action tracking
        self.act_timer = 0
        self.act_timer_on = 1
        self.actions_count = np.zeros([self.num_b, np.max(self.num_c), self.num_e.max(), self.actionCardinality])
        self.actions_hist = self.total_years * np.ones([self.num_b, np.max(self.num_c), self.num_e.max(),
                                                        self.actionCardinality])

        self.shutdown_cost = 1
        self.prev_action = 0
        self.elem_rewards = 0
        self.cat_rewards = 0
        self.penalty = 0
        self.penalty_cat = 0
        self.alpha1 = 1  # condition
        self.alpha2 = 1  # speed

        # performance measures
        self.compatiblity = 0
        self.criticality = 0
        self.compatibility_cat = 0
        self.compatibility_bridge = 0
        self.e_variablity = 0
        self.c_variablity = 0

        self._reset_render_history()

        self.get_initial_state()
        self.initial_run()
        # first year without intervention
        _, _, _, observation = self._act(0)
        return self._obs(observation), self._get_info()

    """ Initial Environment Run ########################################################################################################

        get_initial_state : generate the initial state for structural elements
        initial_run : Propagate the initial state from t = 0, to t = 1 without an intervention
    """

    def get_initial_state(self):
        rng = self.np_random
        for i in range(self.num_b):
            for j in range(self.num_c[i]):
                params = self.pretrained_ssm['AllElemParams'][j][3][0, 0]
                Var_w0 = params[2][0, 0]
                init_ex = params[0]
                init_var = params[1]
                KernelType = params[3]
                Kernel_l = params[5][0]
                X_ControlPoints = params[4]
                for k in range(self.num_e[i, j, 0]):
                    sample_state = self.x_init[0, :] + np.sqrt(self.x_init[1, :]) * rng.standard_normal(3)
                    # attributes of this element: [material, age, latitude, initial condition]
                    attributes = [self.material_ind[j], self.struc_age, self.struc_latitude, sample_state[0]]
                    Kr = 1
                    for im in range(len(KernelType)):
                        Krv = self.RegModel.Kernel_Function(attributes[im], X_ControlPoints[:, im], Kernel_l[im],
                                                            KernelType[im, 0][0])
                        Kr = np.multiply(Kr, Krv)
                    AKr = np.divide(Kr, np.sum(Kr, 1))
                    det_speed_Ex = (AKr @ init_ex).item()
                    det_speed_std = np.sqrt(AKr @ init_var @ np.transpose(AKr) + Var_w0 ** 2).item()
                    if self.fixed_start:
                        sample_state[1] = det_speed_Ex
                    else:
                        sample_state[1] = rng.normal(det_speed_Ex, det_speed_std)
                    self.initial_state[i, j, k, :] = sample_state
        self.x_budget[0] = self.budget

    def initial_run(self):
        self.cs = self.initial_state
        self.e_Ex = np.concatenate([np.zeros(self.cs.shape), np.zeros(self.cs.shape)], axis=3)
        self.e_Ex[:, :, :, 0:3] = self.cs * self.np_random.uniform(0.85, 1.05)
        self.e_Ex[self.e_Ex[:, :, :, 1] > 0, 1] = 0
        self.e_Ex[:, :, :, 2] = 0
        self.e_Var = np.zeros([self.num_b, np.max(self.num_c), self.num_e.max(), 6, 6])
        self.e_Var[:, :, :, :, :] = np.diag(self.init_var)
        for i in range(self.num_b):
            self.cb = i
            for j in range(self.num_c[i]):
                self.cc = j
                for k in range(self.num_e[i, j, 0]):
                    self.ci = k
                    self.true_action(0)
                    if self.deterministic_model == 0:
                        self.estimate_step(self.e_Ex[self.cb, self.cc, self.ci, :],
                                           self.e_Var[self.cb, self.cc, self.ci, :, :], 0)
                self.category_state_update()
            self.bridge_state_update()
        self.cb = 0
        self.cc = self.selected_cat if self.element_lvl else 0
        self.ci = 0
        self.ec = self.num_e[self.cb, self.cc, 0]

    """ Step ########################################################################################################"""

    def step(self, action):
        if self.current_year is None:
            raise RuntimeError("Call reset() before step().")
        if self.current_year >= self.total_years:
            raise RuntimeError("Episode is over (truncated); call reset() before calling step() again.")
        action = self._parse_action(action)
        _, goal, reward, observation = self._act(action)
        truncated = self.current_year >= self.total_years
        if self.render_mode is not None:
            self._record_frame(goal)
            if self.render_mode == "human":
                self.render()
        return self._obs(observation), float(reward), False, truncated, self._get_info()

    def _parse_action(self, action):
        if isinstance(self.action_space, spaces.Discrete):
            a = int(np.asarray(action).reshape(-1)[0])
            if not self.action_space.contains(a):
                raise ValueError(f"Invalid action {action!r} for {self.action_space}")
            return a
        return float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], 0.0, 1.0))

    def _act(self, action):
        if self.bridge_lvl:
            return self.bridge_action_discrete(action) if self.discrete_actions else self.bridge_action(action)
        if self.category_lvl:
            return self.cat_action_discrete(action) if self.discrete_actions else self.cat_action(action)
        return self.elem_action_discrete(action) if self.discrete_actions else self.elem_action(action)

    def _obs(self, observation):
        return np.asarray(observation, dtype=np.float32)

    def _get_info(self):
        years = max(self.current_year, 1)
        return {'year': self.current_year,
                'e_compatibility': 1 - self.compatiblity / years, 'e_criticality': self.criticality / years,
                'c_compatibility': 1 - self.compatibility_cat / years,
                'b_compatibility': 1 - self.compatibility_bridge / years,
                'budget': float(self.x_budget[0])}

    def _advance_year(self, cost):
        """Budget transition and time increment, called once per agent step."""
        self.update_budget(self.fund_priority[self.current_year], cost)
        self.current_year += 1
        self.max_cond = self.max_cond_decay * self.max_cond
        self.act_timer_on = 1
        self.shutdown_cost = 1

    """ Environment Actions ########################################################################################################"""

    def bridge_action(self, goal):
        reward = 0
        state = self.state_bridge_prep(goal, 1)
        new_goal = copy.copy(goal)
        cat_cond = self.c_cs[self.cb, :, 0] if self.deterministic_model else self.c_Ex[self.cb, :, 0]
        state_sum = np.sum(cat_cond)
        min_cat_cond = np.argsort(cat_cond)
        for i in range(self.num_c[self.cb]):
            self.cc = min_cat_cond[i]
            self.ec = self.num_e[self.cb, self.cc, 0]
            goal_cat = self.goal_bridge_to_category(new_goal, state_sum)
            self.cat_action(goal_cat)
            self.bridge_state_update()
            reward += self.cat_rewards
            state_one_cat_update = self.state_prep_2()
            new_goal = self.goal_transition(state, goal, state_one_cat_update)
        if self.bridge_lvl:
            self._advance_year(reward)
        next_state = self.state_bridge_prep(goal, 0)
        return state, goal, reward, next_state

    def bridge_action_discrete(self, action):
        goal = 0
        if action != 0:
            goal = self.agent_bridge(self.state_bridge_prep(0, 0))
        return self.bridge_action(goal)

    def cat_action(self, goal):
        reward = 0
        state = self.state_category_prep(goal, 1)
        new_goal = copy.copy(goal)
        n_e = self.num_e[self.cb, self.cc, 0]
        self.ec = n_e   # element tracker: a new inspection campaign starts for each category
        elem_cond = self.cs[self.cb, self.cc, 0:n_e, 0] if self.deterministic_model else self.e_Ex[self.cb, self.cc, 0:n_e, 0]
        min_elem_cond = np.argsort(elem_cond)
        for i in range(n_e):
            self.ci = min_elem_cond[i]
            if new_goal == 0:
                action = 0
            else:
                state_element = self.state_prep_0()
                if self.include_budget:
                    state_element = np.append(state_element, [self.bridge_priority, self.x_budget[0]])
                action = self.agent_element(state_element, self.cc)
                if action == 0:
                    action = 1
            self.elem_action(action)
            self.category_state_update()
            self.get_rewards_cat(state)
            reward += self.cat_rewards
            state_one_elem_update = self.state_prep_1()
            new_goal = self.goal_transition(state, goal, state_one_elem_update)
            state[0:len(state_one_elem_update)] = state_one_elem_update
        if self.category_lvl:
            self._advance_year(reward)
        else:
            self.cat_rewards = copy.copy(reward)
        next_state = self.state_category_prep(goal, 0)
        return state, goal, reward, next_state

    def cat_action_discrete(self, action):
        goal = 0
        if action != 0:
            goal = self.agent_category(self.state_category_prep(0, 0), self.cc)
        return self.cat_action(goal)

    def elem_action(self, action):
        if self.element_lvl:
            self.cc = self.selected_cat
            state = self.state_element_prep()
        self.compatibility_action(action, 0)
        self.true_action(action)
        if self.deterministic_model == 0:
            self.estimate_step(self.e_Ex[self.cb, self.cc, self.ci, :], self.e_Var[self.cb, self.cc, self.ci, :, :],
                               action)
        self.ec = self.ec - 1
        self.count_action(action)
        self.compatibility_action(action, 1)
        self.get_rewards_elem(action)
        reward = self.elem_rewards
        if self.element_lvl:
            self._advance_year(reward)
            next_state = self.state_element_prep()
            return state, action, reward, next_state

    def elem_action_discrete(self, action):
        if action != 0:
            goal = self.agent_one_element(self.state_element_prep(), self.cc)
            action = self.goal_to_action_index(goal)
        return self.elem_action(action)

    """ Rewards ########################################################################################################

    get_rewards_elem : get the costs/rewards from actions on elements
    get_rewards_cat : get the costs/rewards from actions on categories
    check_action_limits : determine if a penalty exist due to repeating the same action
    """

    def get_rewards_elem(self, action):
        sc_act = 0
        act_check = self.check_action_limits()
        # shutdown cost (charged once per year, for the most expensive action)
        if self.shutdown_cost:
            if action > 0:
                sc_act = self.action_costs_fixed[self.cc][action] + self.action_costs[self.cc][action]
            self.shutdown_cost = 0
            self.prev_action = action
        elif self.prev_action < action:
            sc_act = -1 + (self.action_costs[self.cc][action] - self.action_costs[self.cc][self.prev_action])
            self.prev_action = action

        state = self.cs if self.deterministic_model else self.e_Ex
        cond = state[self.cb, self.cc, self.ci, 0]
        speed = state[self.cb, self.cc, self.ci, 1]
        if action == 4:
            elem_cost = sc_act
        elif action > 0:
            elem_cost = self.action_costs[self.cc][action] * self.action_costs_const[self.cc] / cond + sc_act
        else:
            elem_cost = 0

        budget_exhausted = self.include_budget and self.x_budget[0] < 0 and action > 0
        if cond < self.element_critical_cond or speed < self.element_critical_speed or budget_exhausted or act_check:
            elem_cost = -1 + elem_cost + self.action_costs[self.cc][3]
        self.elem_rewards = elem_cost

    def get_rewards_cat(self, state):
        if state[0] <= self.shutdown_cond or state[1] <= self.shutdown_speed:
            cat_cost = -1 + self.action_costs[self.cc][4]
        else:
            cat_cost = 0
        self.cat_rewards = self.elem_rewards + cat_cost

    def check_action_limits(self):
        if self.bridge_lvl:
            scale = self.num_e[self.cb, self.cc, 0] * self.num_c[self.cb]
        elif self.category_lvl:
            scale = self.num_e[self.cb, self.cc, 0]
        else:
            scale = self.total_years / 100
        counts = self.actions_count[self.cb, self.cc, self.ci]
        return int(counts[4] > 2 * scale or counts[3] > 4 * scale or counts[2] > 8 * scale or counts[1] > 16 * scale)

    """ State Propagation in Time ########################################################################################################

        true_action : applies an action on the true state (relies on true_step)
        true_step : advances the true state from (t) to (t+1)
        estimate_step : applies an action on the deterioration state and advance the state from (t) to (t+1)
        update_budget : changes the budget over time
        gen_observations : generates observations from the true state
        count_action : counter for time since the last action over time + actions counter
    """

    def true_action(self, action):
        stall_counter = 0
        max_stall = 50
        if action == 0:  # do nothing
            min_cond, _ = self.ST.original_to_transformed(self.min_cond)
            n_e = self.num_e[self.cb, self.cc, 0]
            cond_1 = self.cs[self.cb, self.cc, 0:n_e, 0] <= min_cond
            if n_e < self.num_e.max():
                check_1 = self.cs[self.cb, self.cc, :, 0] != 0
                cond_1 = np.concatenate((cond_1, check_1[n_e:]))
            if cond_1[self.ci]:
                self.cs[self.cb, self.cc, cond_1, 0] = min_cond
                next_state = self.cs[self.cb, self.cc, self.ci, :]
            else:
                next_state = self.true_step(self.cs[self.cb, self.cc, self.ci, :], action)
                # resample until the deterioration speed/acceleration are physically plausible
                while next_state[1] > 0 or next_state[2] > 0.005:
                    stall_counter += 1
                    next_state = self.true_step(self.cs[self.cb, self.cc, self.ci, :], action)
                    if stall_counter > max_stall:
                        next_state[1] = -abs(next_state[1])
                        if next_state[2] > 0.005:
                            next_state[2] = -next_state[2]
        elif action < 4:  # maintain
            next_state = self.true_step(self.cs[self.cb, self.cc, self.ci, :], action)
            max_cond, _ = self.ST.original_to_transformed(self.max_cond)
            if next_state[0] > 0.99 * max_cond:
                next_state[0] = 0.99 * max_cond
            if next_state[1] > 0:
                next_state[1] = self.cs[self.cb, self.cc, self.ci, 1]
            if next_state[2] > 0.01:
                next_state[2] = self.cs[self.cb, self.cc, self.ci, 2]
        else:  # replace
            self.max_cond = copy.copy(self.max_cond_original)
            max_cond, _ = self.ST.original_to_transformed(self.max_cond)
            next_state = np.array([max_cond, -0.1, -0.001])
        self.cs[self.cb, self.cc, self.ci, :] = next_state
        if self.deterministic_model == 0:
            self.gen_observations()

    def true_step(self, state, action):
        if action == 0:
            int_noise = np.zeros(3)
        else:
            true_mu = copy.copy(self.int_true[self.cc][action - 1, :])
            true_Sigma = np.diag(self.int_true_var[action - 1, :])
            # effectiveness of an intervention decays with the time since the same intervention
            if self.actions_hist[self.cb, self.cc, self.ci, action] != self.total_years:
                ind_year = (self.current_year - self.actions_hist[self.cb, self.cc, self.ci, action]) * 2
                ind_year = min(ind_year, self.CDF['CDF'][0, action - 1].size - 1)
                self.alpha1 = self.CDF['CDF'][0, action - 1][0, int(ind_year)]
                self.alpha2 = self.CDF['CDF'][0, action + 2][0, int(ind_year)]
                true_mu[0], true_Sigma[0, 0] = true_mu[0] * self.alpha1, true_Sigma[0, 0] * self.alpha1 ** 2
                true_mu[1], true_Sigma[1, 1] = true_mu[1] * self.alpha2, true_Sigma[1, 1] * self.alpha2 ** 2
            # true_Sigma is diagonal
            int_noise = true_mu + np.sqrt(np.diag(true_Sigma)) * self.np_random.standard_normal(3)
        process_noise = self.Q_chol_cat[self.cc] @ self.np_random.standard_normal(3)
        return self.A @ np.asarray(state).squeeze() + process_noise + int_noise

    def estimate_step(self, mu, var, action):
        if action == 0 or action == 4:
            int_mu = np.zeros([3])
            int_Sigma = np.zeros([3, 3])
            Q_int = np.zeros([6, 6])
            self.Am[0:3, 3:6] = np.zeros([3, 3])
        else:
            int_mu = copy.copy(self.int_Ex[self.cc][action - 1])
            int_Sigma = copy.copy(np.diag(self.int_var[0][action - 1]))
            Q_int = self.int_Q[action - 1]
            self.Am[0:3, 3:6] = np.eye(3)
        all_noise = sp.block_diag(self.Q, np.zeros([3, 3])) + Q_int
        mu = copy.copy(mu)
        var = copy.copy(var)
        # check for actions timeline
        self.actions_hist[self.cb, self.cc, self.ci, :] += 1
        self.actions_hist[self.cb, self.cc, self.ci, :] = np.minimum(self.actions_hist[self.cb, self.cc, self.ci, :],
                                                                     self.total_years)
        if action != 4:
            self.actions_hist[self.cb, self.cc, self.ci, action] = 0
            int_mu[0], int_Sigma[0, 0] = int_mu[0] * self.alpha1, int_Sigma[0, 0] * self.alpha1 ** 2
            int_mu[1], int_Sigma[1, 1] = int_mu[1] * self.alpha2, int_Sigma[1, 1] * self.alpha2 ** 2
        else:
            self.actions_hist[self.cb, self.cc, self.ci, :] = self.total_years
        mu[3:6] = int_mu
        var[3:6, 3:6] = int_Sigma
        if action != 4:
            mu_pred = self.Am @ mu
            var_pred = self.Am @ var @ self.Am.T + all_noise
        else:
            self.max_cond = copy.copy(self.max_cond_original)
            max_cond, _ = self.ST.original_to_transformed(self.max_cond)
            mu_pred = np.array([max_cond, -0.1, -0.001, 0, 0, 0])
            var_pred = np.diag([1, 0.025 ** 2, 0.0025 ** 2, 0, 0, 0])
        # update with observations (Kalman filter)
        y = self.y[self.cc, self.ci]
        if not np.isnan(y):
            Fm = self.Fm[np.newaxis, :]
            er = y - (Fm @ mu_pred).item()
            var_xy = (Fm @ var_pred @ Fm.T).item() + self.inspector_std[self.inspector, 1].item() ** 2
            Kg = var_pred @ Fm.T / var_xy
            mu_pred = mu_pred + Kg.squeeze() * er
            var_pred = (np.eye(6) - Kg @ Fm) @ var_pred
        # constrain the deterioration speed to be non-positive (PDF truncation)
        if mu_pred[1] + 2 * np.sqrt(var_pred[1, 1]) > 0:
            if mu_pred[1] < mu[1] and action > 0:
                self.SC.d[0] = copy.copy(mu[1])
            mu_out, var_out = self.SC.state_constraints(mu_pred, var_pred)
            if mu_out[1] != -np.inf:
                mu_pred, var_pred = mu_out, var_out
            else:
                mu_pred[1] = -1e-2
                mu_pred[2] = -1e-4
        # bound the condition to [min_cond, max_cond]
        min_cond, _ = self.ST.original_to_transformed(self.min_cond)
        max_cond, _ = self.ST.original_to_transformed(self.max_cond)
        mu_pred[0] = np.clip(mu_pred[0], min_cond, max_cond)
        if mu_pred[1] == -np.inf:
            mu_pred[1] = mu[1]
        self.e_Ex[self.cb, self.cc, self.ci, :] = mu_pred
        self.e_Var[self.cb, self.cc, self.ci, :, :] = var_pred

    def update_budget(self, fund_pr, cost):
        # income only in the years where the bridge receives funding
        self.x_budget[2] = self.budget * self.bridge_priority if fund_pr < self.bridge_priority else 0.0
        self.x_budget[1] = cost
        self.x_budget = self.A_budget @ self.x_budget

    def gen_observations(self):
        if self.ec == self.num_e[self.cb, self.cc, 0] or self.element_lvl:
            self.inspector = self.np_random.integers(1, self.inspector_std[:, 0].max(), 1)
            self.y = np.nan * np.zeros([self.num_c[self.cb], np.max(self.num_e[self.cb, :, 0])])
        if (np.mod(self.current_year, self.inspection_frq[self.cb]) == 0 and self.current_year != 0) \
                or self.current_year == 1:
            obs_noise = self.np_random.normal(0.0, self.inspector_std[self.inspector, 1].item())
            self.y[self.cc, self.ci] = self.cs[self.cb, self.cc, self.ci, 0] + obs_noise
        else:
            self.y[self.cc, self.ci] = np.nan

    def count_action(self, action):
        if action > 0 and self.act_timer_on:
            self.act_timer = 0
            self.act_timer_on = 0
        elif self.act_timer_on:
            self.act_timer += 1
        self.actions_count[self.cb, self.cc, self.ci, action] += 1

    """ Deterioration State Aggregation ########################################################################################################"""

    def category_state_update(self):
        n_e = self.num_e[self.cb, self.cc, 0]
        weights = np.ones(n_e) / n_e
        Ex_c, Var_c = self.ME.gaussian_mixture(weights, self.e_Ex[self.cb, self.cc], self.e_Var[self.cb, self.cc])
        self.c_Ex[self.cb, self.cc, :] = Ex_c[0:3]
        self.c_Var[self.cb, self.cc, :, :] = Var_c[0:3, 0:3]
        self.c_cs[self.cb, self.cc, :] = np.mean(self.cs[self.cb, self.cc, 0:n_e], axis=0)

    def bridge_state_update(self):
        n_c = self.num_c[self.cb]
        weights = np.ones(n_c) / n_c
        Ex_b, Var_b = self.ME.gaussian_mixture(weights, self.c_Ex[self.cb], self.c_Var[self.cb])
        self.b_Ex[self.cb, :] = Ex_b
        self.b_Var[self.cb, :, :] = Var_b
        self.b_cs[self.cb, :] = np.mean(self.c_cs[self.cb, 0:n_c], axis=0)

    """ Observation construction ########################################################################################################"""

    def transform_to_original(self, state):
        or_state = np.zeros(state.shape[0])
        or_state[0] = self.ST.transformed_to_original(state[0])
        or_state[1] = self.ST.transformed_to_original_speed(state[0], state[1], 1.0)[0]
        return or_state

    def assemble_state(self, state):
        if self.element_lvl and self.extended_obs:
            state = np.append(state, [self._element_condition_std(), self._years_since_last_action(),
                                      self.total_years - self.current_year])
        elif self.category_lvl:
            state = np.append(state, self.e_variablity)
        elif self.bridge_lvl:
            state = np.append(state, self.c_variablity)
        if self.include_budget:
            state = np.append(state, [self.bridge_priority, self.x_budget[0]])
        return state

    def _element_condition_std(self):
        if self.deterministic_model:
            return 0.0
        mu = self.e_Ex[self.cb, self.cc, self.ci, 0]
        std = np.sqrt(self.e_Var[self.cb, self.cc, self.ci, 0, 0])
        return float(self.ST.transformed_to_original(mu + std) - self.ST.transformed_to_original(mu - std)) / 2

    def _years_since_last_action(self):
        return float(min(self.act_timer, self.total_years))

    def state_element_prep(self):
        return self.assemble_state(self.state_prep_0())

    def state_category_prep(self, goal, compatibility_check):
        if compatibility_check == 1:
            self.compatibility_goal_cat(goal)
        return self.assemble_state(self.state_prep_1())

    def state_bridge_prep(self, goal, compatibility_check):
        if compatibility_check == 1:
            self.compatibility_goal_bridge(goal)
        return self.assemble_state(self.state_prep_2())

    def state_prep_0(self):
        src = self.cs if self.deterministic_model else self.e_Ex
        return self.transform_to_original(copy.deepcopy(src[self.cb, self.cc, self.ci, 0:2]))

    def state_prep_1(self):
        n_e = self.num_e[self.cb, self.cc, 0]
        if self.deterministic_model:
            state_tr = copy.deepcopy(self.c_cs[self.cb, self.cc, 0:2])
            self.e_variablity = np.std(self.cs[self.cb, self.cc, 0:n_e, 0])
        else:
            state_tr = copy.deepcopy(self.c_Ex[self.cb, self.cc, 0:2])
            self.e_variablity = np.std(self.e_Ex[self.cb, self.cc, 0:n_e, 0])
        return self.transform_to_original(state_tr)

    def state_prep_2(self):
        if self.deterministic_model:
            state_tr = copy.deepcopy(self.b_cs[self.cb, 0:2])
            self.c_variablity = np.std(self.c_cs[self.cb, 0:self.num_c[self.cb], 0])
        else:
            state_tr = copy.deepcopy(self.b_Ex[self.cb, 0:2])
            self.c_variablity = np.sqrt(self.b_Var[self.cb, 0, 0])
        return self.transform_to_original(state_tr)

    """ Rendering ########################################################################################################"""

    def _reset_render_history(self):
        self.plt_y, self.plt_R, self.plt_true_c, self.plt_true_s = [], [], [], []
        self.plt_Ex, self.plt_var, self.plt_Ex_dot, self.plt_var_dot = [], [], [], []
        self.plt_goal, self.plt_t = [], []

    def _record_frame(self, goal):
        if self.element_lvl:
            idx = (self.cb, self.cc, self.ci)
            Ex, Var, cs = self.e_Ex[idx], self.e_Var[idx], self.cs[idx]
            y = self.y[self.cc, self.ci]
            self.plt_y.append(y)
            self.plt_R.append(np.nan if np.isnan(y) else self.inspector_std[self.inspector, 1].item() ** 2)
        elif self.category_lvl:
            Ex, Var, cs = self.c_Ex[self.cb, self.cc], self.c_Var[self.cb, self.cc], self.c_cs[self.cb, self.cc]
            self.plt_y.append(np.nan)
            self.plt_R.append(np.nan)
        else:
            Ex, Var, cs = self.b_Ex[self.cb], self.b_Var[self.cb], self.b_cs[self.cb]
            self.plt_y.append(np.nan)
            self.plt_R.append(np.nan)
        self.plt_Ex.append(Ex[0])
        self.plt_var.append(Var[0, 0])
        self.plt_Ex_dot.append(Ex[1])
        self.plt_var_dot.append(Var[1, 1])
        self.plt_true_c.append(cs[0])
        self.plt_true_s.append(cs[1])
        self.plt_goal.append(float(goal))
        self.plt_t.append(self.current_year)
        for name in ('plt_Ex', 'plt_var', 'plt_Ex_dot', 'plt_var_dot', 'plt_y', 'plt_R', 'plt_t',
                     'plt_true_c', 'plt_true_s', 'plt_goal'):
            setattr(self, name, getattr(self, name)[-20:])

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() called without a render_mode; pass render_mode='human' or 'rgb_array'.")
            return None
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._fig is None or not plt.fignum_exists(self._fig.number):
                self._fig = plt.figure(figsize=(10, 4))
            fig = self._fig
            fig.clf()
            self._draw(fig)
            plt.show(block=False)
            plt.pause(0.01)
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10, 4))
        canvas = FigureCanvasAgg(fig)
        self._draw(fig)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

    def _draw(self, fig):
        ax1, ax2 = fig.subplots(1, 2)
        if not self.plt_t:
            return
        t = np.array(self.plt_t)
        if self.deterministic_model == 0:
            self.state_plot(np.array(self.plt_Ex), np.array(self.plt_var), np.array(self.plt_y),
                            np.array(self.plt_R), t, 'condition', ax1, ax2)
            self.state_plot(np.array(self.plt_Ex_dot), np.array(self.plt_var_dot), np.array(self.plt_y),
                            np.array(self.plt_R), t, 'speed', ax1, ax2, np.array(self.plt_Ex))
        true_cond = self.ST.transformed_to_original(np.array(self.plt_true_c))
        true_speed = self.ST.transformed_to_original_speed(np.array(self.plt_true_c), np.array(self.plt_true_s),
                                                           np.ones(len(self.plt_true_s)))[0]
        ax1.plot(t, true_cond, 'k', label='True')
        ax2.plot(t, true_speed, 'k')
        ax1.legend(loc="lower left")
        goal = np.array(self.plt_goal)
        if self.element_lvl and not self.discrete_actions:
            ax1.bar(t, 75 * goal / 4 + 25)
        else:
            ax1.bar(t, 75 * goal + 25)
        ax1.set(xlabel='Time (Year)', ylabel='Deterioration Condition')
        ax1.set_ylim([25, 100])
        ax2.set(xlabel='Time (Year)', ylabel='Deterioration Speed')
        fig.tight_layout()

    def state_plot(self, mu, var, y, R, years, plot_type, ax1, ax2, *args):
        color_std = 'b'
        if plot_type == 'condition':
            mu_cond_original = self.ST.transformed_to_original(mu)
            y_original = self.ST.transformed_to_original(y)
            r_above = self.ST.transformed_to_original(y + 2 * np.sqrt(R)) - y_original
            r_under = y_original - self.ST.transformed_to_original(y - 2 * np.sqrt(R))
            std = np.sqrt(var)
            ax1.plot(years, mu_cond_original, label='Estimate')
            ax1.plot(years, y_original, 'bo')
            if years.size > 1 and not np.all(np.isnan(y_original)):
                ax1.errorbar(years, y_original, np.array([r_under, r_above]), linestyle='dotted')
            for k in (1, 2):
                ax1.fill_between(years, self.ST.transformed_to_original(mu - k * std),
                                 self.ST.transformed_to_original(mu + k * std), color=color_std, alpha=.1)
        elif plot_type == 'speed':
            mu_dot, std_dot_1p, std_dot_1n, std_dot_2p, std_dot_2n = \
                self.ST.transformed_to_original_speed(args[0], mu, var)
            ax2.plot(years, mu_dot)
            ax2.fill_between(years, std_dot_1n, std_dot_1p, color=color_std, alpha=.1)
            ax2.fill_between(years, std_dot_2n, std_dot_2p, color=color_std, alpha=.1)

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None

    """ Expert evaluation ########################################################################################################"""

    def test_env(self, episodes_num, plot=True, save_dir='.'):
        """Evaluate the built-in expert decision maker for ``episodes_num`` episodes.

        Returns a dict with the mean/std discounted cost and the average compatibility metrics.
        Episode ``ep`` is seeded with ``ep`` so evaluations are reproducible.
        """
        years = np.arange(0, self.total_years - 1)
        n_years = years.size
        total_reward_vec = np.zeros(episodes_num)
        compat_vec = np.zeros(episodes_num)
        crit_vec = np.zeros(episodes_num)
        cond_mean, cond_std, speed_mean, speed_std = [], [], [], []
        q_vals = []
        state_action, state_noaction = [], []
        interval_vec = np.zeros(n_years)
        compat_key = {0: 'e_compatibility', 1: 'c_compatibility', 2: 'b_compatibility'}[self.infra_lvl]
        for ep in range(episodes_num):
            state, _ = self.reset(seed=ep)
            mu_vec = np.zeros([3, n_years])
            var_vec = np.zeros([3, 3, n_years])
            mu_true = np.zeros([3, n_years])
            obs, R = np.full(n_years, np.nan), np.full(n_years, np.nan)
            reward_vec = np.zeros(n_years)
            act_vec = np.zeros(n_years)
            cond_vec, speed_vec = np.zeros(n_years), np.zeros(n_years)
            goal_years = []
            episode_reward = 0.0
            info = {}
            for k in range(n_years):
                prev_state = state.copy()
                goal = self.decision_maker(state, self.cc)
                if k == 0 and self.pretrained_agents and self.element_lvl and not self.discrete_actions:
                    q_vals.append(self.DM.evaluate_agent_Qval(state, self.cc))
                state, reward, _, truncated, info = self.step(goal)
                episode_reward += (reward / 20) * 0.97 ** k
                reward_vec[k] = episode_reward
                act_vec[k] = goal
                if goal > 0:
                    goal_years.append(k)
                    state_action.append(prev_state[0])
                else:
                    state_noaction.append(prev_state[0])
                cond_vec[k], speed_vec[k] = state[0], state[1]
                if episodes_num == 1:
                    ex, var, true = self._level_state()
                    mu_vec[:, k], var_vec[:, :, k], mu_true[:, k] = ex, var, true
                    if self.element_lvl and not np.isnan(self.y[self.cc, self.ci]):
                        obs[k] = self.y[self.cc, self.ci]
                        R[k] = self.inspector_std[self.inspector, 1].item() ** 2
            total_reward_vec[ep] = episode_reward
            compat_vec[ep] = info[compat_key]
            crit_vec[ep] = info['e_criticality']
            cond_mean.append(np.mean(cond_vec)); cond_std.append(np.std(cond_vec))
            speed_mean.append(np.mean(speed_vec)); speed_std.append(np.std(speed_vec))
            intervals = np.diff(np.insert(np.array(goal_years, dtype=int), 0, 0)).astype(int)
            np.add.at(interval_vec, intervals[intervals < n_years], 1)
        results = {'mean_cost': float(np.mean(total_reward_vec)), 'std_cost': float(np.std(total_reward_vec)),
                   'compatibility': float(np.mean(compat_vec)), 'criticality': float(np.mean(crit_vec)),
                   'condition': (float(np.mean(cond_mean)), float(np.mean(cond_std))),
                   'speed': (float(np.mean(speed_mean)), float(np.mean(speed_std)))}
        if q_vals:
            results['q_estimate'] = (float(np.mean(q_vals)), float(np.std(q_vals)))
        msg = (f"> Avg. cost: {results['mean_cost']:.3f}, Std. cost: {results['std_cost']:.3f}, "
               f"Avg. compatibility: {100 * results['compatibility']:.1f}%")
        if self.element_lvl:
            msg += f", Avg. criticality: {100 * results['criticality']:.1f}%"
        print(msg)
        if plot:
            from matplotlib.figure import Figure
            fig = Figure(figsize=(15, 14))
            if episodes_num == 1:
                ax1, ax2, ax3, ax4 = fig.subplots(4, 1)
                self.state_plot(mu_vec[0], var_vec[0, 0], obs, R, years, 'condition', ax1, ax2)
                self.state_plot(mu_vec[1], var_vec[1, 1], obs, R, years, 'speed', ax1, ax2, mu_vec[0])
                if self.deterministic_model == 0:
                    ax1.plot(years, self.ST.transformed_to_original(mu_true[0]), 'k', label='True')
                ax1.set(ylabel='Condition')
                ax1.legend(loc='lower left')
                ax2.set(ylabel='Speed')
                ax3.plot(years, reward_vec)
                ax3.set(xlabel='Time (Year)', ylabel='Cumulative Cost')
                ax4.bar(years, act_vec)
                ax4.set(xlabel='Time (Year)', ylabel='Goals')
                path = os.path.join(save_dir, 'test_policy_single.png')
            else:
                ax1, ax2, ax3 = fig.subplots(3, 1)
                ax1.hist(state_action, density=True)
                ax1.set(xlabel='Condition with action', ylabel='Probability')
                ax2.hist(state_noaction, density=True)
                ax2.set(xlabel='Condition without action', ylabel='Probability')
                ax3.bar(years, interval_vec)
                ax3.set(xlabel='Interval between interventions (years)', ylabel='Count')
                path = os.path.join(save_dir, 'test_policy_multi.png')
            fig.tight_layout()
            fig.savefig(path)
            results['figure'] = path
        return results

    def _level_state(self):
        """(estimate, covariance, true state) of the entity controlled at the current level."""
        if self.element_lvl:
            idx = (self.cb, self.cc, self.ci)
            ex, var, true = self.e_Ex[idx][0:3], self.e_Var[idx][0:3, 0:3], self.cs[idx][0:3]
        elif self.category_lvl:
            ex, var, true = self.c_Ex[self.cb, self.cc], self.c_Var[self.cb, self.cc], self.c_cs[self.cb, self.cc]
        else:
            ex, var, true = self.b_Ex[self.cb], self.b_Var[self.cb], self.b_cs[self.cb]
        if self.deterministic_model:
            return true, np.zeros((3, 3)), true
        return ex, var, true

    """ Performance Metrics ########################################################################################################"""

    def compatibility_action(self, action, action_flag):
        state = self.cs if self.deterministic_model else self.e_Ex
        cond = state[self.cb, self.cc, self.ci, 0]
        if action_flag == 0:  # before the action is applied
            if (cond > 50 and action == 4) or (cond > 80 and action > 2) or (cond < 30 and action < 3) \
                    or (state[self.cb, self.cc, self.ci, 1] > -0.1 and action == 1):
                self.compatiblity += 1
        elif cond < self.element_critical_cond:  # after the action is applied
            self.criticality += 1

    def _goal_incompatible(self, cond, goal):
        return (cond > self.functional_cond and goal > 0.9 * (1 - self.functional_cond / self.max_cond)) or \
               (cond < self.shutdown_cond and goal <= 0)

    def compatibility_goal_cat(self, goal):
        cond = self.c_cs[self.cb, self.cc, 0] if self.deterministic_model else self.c_Ex[self.cb, self.cc, 0]
        self.compatibility_cat += int(self._goal_incompatible(cond, goal))

    def compatibility_goal_bridge(self, goal):
        cond = self.b_cs[self.cb, 0] if self.deterministic_model else self.b_Ex[self.cb, 0]
        self.compatibility_bridge += int(self._goal_incompatible(cond, goal))

    """ Fixed decision maker / goal handling ########################################################################################################"""

    def decision_maker(self, state, cc=0):
        """Expert action for the current level (action index at element level, goal otherwise)."""
        if self.discrete_actions:
            if self.element_lvl:
                return self.agent_element_discrete(state, cc)
            return self.agent_high_discrete(state)
        if self.element_lvl:
            return self.agent_element(state, cc)
        if self.category_lvl:
            return self.agent_category(state, cc)
        return self.agent_bridge(state)

    def goal_to_action_index(self, goal):
        int_ref = self.int_true if self.deterministic_model else self.int_Ex
        thresholds = [int_ref[self.cc][2][0] / 75, int_ref[self.cc][1][0] / 75, int_ref[self.cc][0][0] / 75, 0]
        for index_a, th in zip((4, 3, 2, 1), thresholds):
            if goal > th:
                return index_a
        return 0

    def goal_bridge_to_category(self, goal, state_sum):
        cat_cond = self.c_cs[self.cb, self.cc, 0] if self.deterministic_model else self.c_Ex[self.cb, self.cc, 0]
        target = self.max_cond if goal == 1 else self.b_min_functional_state[0]
        n_c = self.num_c[self.cb]
        return max((target - cat_cond) / (target * n_c - state_sum) * goal * n_c, 0)

    @staticmethod
    def goal_transition(state, goal, next_state, goal_dim=0):
        # max(next_goal, 0) to avoid negative goals; min(next_goal, goal) to avoid actions due to deterioration
        return min(max((state[goal_dim] + goal * 75 - next_state[goal_dim]) / 75, 0), goal)


# backwards compatible name (v1)
infra_planner = InfraPlannerEnv
