""" Infra Planner ########################################################################################################

    Infra Planner is a custom Gymnasium environment to plan interventions on infrastructure.
    Developed by: Zachary Hamida
    Webpage: https://zachamida.github.io

    Analysis levels (``infra_lvl``):
        0 : element level   - action space Discrete(5) (0: do nothing, 1-3: maintenance, 4: replace)
        1 : category level  - action space Box(0, 1, (1,)) goal (condition improvement / 75)
        2 : bridge level    - action space Box(0, 1, (1,)) goal (condition improvement / 75)
        3 : network level   - action space Box(0, 1, (1,)) goal (average condition improvement / 75)
    With ``discrete_actions=True`` every level uses Discrete(2) (0: do nothing, 1: let the expert decide).

    A goal set at a level is passed down the hierarchy network -> bridges -> structural categories ->
    elements. A goal is a target for the mean condition of the structure: its condition at the start of the
    year plus ``goal * 75``. The sub-structures are visited from the worst to the best condition, each
    receives a share of the goal, and the remaining goal is the distance to the target (the improvement
    achieved since the start of the year counts), until the target is reached.

    Episodes are truncated (``truncated=True``) after ``total_years`` years; the environment never
    terminates on its own.

    The simulation is split into modules:
        parameters     model parameters (InfraParameters)
        deterioration  true / estimated deterioration states (DeteriorationModel)
        interventions  intervention effects and bookkeeping (InterventionModel)
        inspections    inspection data (InspectionModel)
        rewards        rewards and budget (RewardModel, BudgetModel)
        metrics        compatibility / criticality metrics (PerformanceMetrics)
        rendering      plots (Renderer)
        evaluation     evaluation of the expert decision makers
"""
import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from InfrastructuresPlanner.envs.decision_makers import decision_maker
from InfrastructuresPlanner.envs.deterioration import DeteriorationModel
from InfrastructuresPlanner.envs.evaluation import evaluate_expert
from InfrastructuresPlanner.envs.inspections import InspectionModel
from InfrastructuresPlanner.envs.interventions import InterventionModel
from InfrastructuresPlanner.envs.layout import BridgeLayout
from InfrastructuresPlanner.envs.metrics import PerformanceMetrics
from InfrastructuresPlanner.envs.parameters import CATEGORY_NAMES, InfraParameters
from InfrastructuresPlanner.envs.rendering import Renderer
from InfrastructuresPlanner.envs.rewards import BudgetModel, RewardModel

LEVELS = ('element', 'category', 'bridge', 'network')
_FIXED_SEED_VALUE = 1


class InfraPlannerEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, fixed_seed=False, infra_lvl=0, *, discrete_actions=False, include_budget=False,
                 deterministic_model=False, selected_cat=0, fixed_start=False, total_years=100,
                 extended_obs=False, pretrained_agents=False, render_mode=None, params=None):
        """
        Args:
            fixed_seed: if True, every ``reset()`` without an explicit seed replays the same episode.
            infra_lvl: 0 element, 1 structural category, 2 bridge, 3 network of bridges.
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
            params: model parameters (``InfraParameters``); defaults to the calibrated parameters.
        """
        if infra_lvl not in range(len(LEVELS)):
            raise ValueError(f"infra_lvl must be one of {dict(enumerate(LEVELS))}, got {infra_lvl}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}, got {render_mode}")
        if extended_obs and infra_lvl != 0:
            raise ValueError("extended_obs is only available at the element level (infra_lvl=0)")
        if not 0 <= selected_cat < len(CATEGORY_NAMES):
            raise ValueError(f"selected_cat must be in [0, {len(CATEGORY_NAMES) - 1}]")

        self.infra_lvl = infra_lvl
        self.level = LEVELS[infra_lvl]
        self.fixed_seed = bool(fixed_seed)
        self.discrete_actions = bool(discrete_actions)
        self.include_budget = bool(include_budget)
        self.deterministic_model = bool(deterministic_model)
        self.selected_cat = selected_cat
        self.fixed_start = bool(fixed_start)
        self.total_years = int(total_years)
        self.extended_obs = bool(extended_obs)
        self.pretrained_agents = bool(pretrained_agents)
        self.render_mode = render_mode

        self.params = params if params is not None else InfraParameters()
        self.network = self.params.network    # network[b, c]: number of elements of category c in bridge b
        self.n_bridges, self.n_categories = self.network.shape
        # structural categories as layers, element locations and IDs
        self.layout = BridgeLayout(self.network, self.params.layer_order, self.params.element_layout)

        # simulation modules
        self.deterioration = DeteriorationModel(self.params)
        self.interventions = InterventionModel(self.params, self.total_years)
        low, high = self.params.inspection_interval
        self.inspections = InspectionModel(self.network, n_inspectors=self.params.n_inspectors,
                                           error_std_range=self.params.inspector_error_std,
                                           frequency_range=(low, high + 1))   # integers() excludes the upper bound
        self.rewards = RewardModel(self.params, self.include_budget)
        self.budget = BudgetModel(self.total_years)
        self.metrics = PerformanceMetrics(self.params)
        self.experts = decision_maker(np.asarray(self.params.int_Ex), self.include_budget, self.params.shutdown_cond,
                                      self.discrete_actions, self.params.b_min_functional_state,
                                      pretrained_agents=self.pretrained_agents)
        goal_scale = 4 if (self.level == 'element' and not self.discrete_actions) else 1
        self.renderer = Renderer(self.deterioration.ST, render_mode, goal_scale, self.deterministic_model)

        self.action_space = self._make_action_space()
        self.observation_space = self._make_observation_space()
        self.current_year = None

    def _make_action_space(self):
        if self.discrete_actions:
            return spaces.Discrete(2)
        if self.level == 'element':
            return spaces.Discrete(5)
        return spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

    def _make_observation_space(self):
        low, high = [0.0, -20.0], [100.0, 0.0]          # condition | speed
        if self.level == 'element' and self.extended_obs:
            # condition std | years since last intervention | years remaining
            low += [0.0, 0.0, 0.0]
            high += [100.0, float(self.total_years), float(self.total_years)]
        elif self.level in ('category', 'bridge'):
            low += [0.0]                                # variability
            high += [100.0]
        elif self.level == 'network':
            low += [0.0] + [0.0, -20.0] * self.n_bridges     # variability | [condition, speed] of each bridge
            high += [100.0] + [100.0, 0.0] * self.n_bridges
        if self.include_budget:
            low += [0.0, -np.inf]                       # bridge priority | available budget
            high += [1.0, np.inf]
        return spaces.Box(np.array(low, dtype=np.float32), np.array(high, dtype=np.float32), dtype=np.float32)

    """ Reset ########################################################################################################"""

    def reset(self, *, seed=None, options=None):
        if seed is None and self.fixed_seed:
            seed = _FIXED_SEED_VALUE
        super().reset(seed=seed)
        rng = self.np_random

        if self.fixed_start:
            self.x_init = np.array([[75, -0.15, -0.005], [0.001 ** 2, 0.0001 ** 2, 0.00001 ** 2]])
        else:
            self.x_init = np.array([[rng.integers(35, 90), rng.uniform(-1.5, -0.15), -0.005],
                                    [10 ** 2, 0.05 ** 2, 0.001 ** 2]])
        initial_budget = rng.uniform(self.params.min_budget, self.params.max_budget)

        # cursor on the structure being processed: bridge, category, element, remaining elements
        self.cb, self.cc, self.ci, self.ec = 0, self._default_category(), 0, 0
        self.current_year = 0

        self.inspections.reset(rng)
        self.budget.reset(rng, initial_budget)
        self.deterioration.reset()
        self.interventions.reset()
        self.rewards.reset()
        self.metrics.reset()
        self.renderer.reset()

        initial_state = self.deterioration.sample_initial_state(rng, self.x_init, self.fixed_start)
        self._initial_run(initial_state)
        # first year without intervention
        _, _, _, observation = self._act(0)
        return self._obs(observation), self._get_info()

    def _default_category(self):
        return self.selected_cat if self.level == 'element' else 0

    def _initial_run(self, initial_state):
        """Propagate every element from t = 0 to t = 1 without intervention."""
        det = self.deterioration
        det.initialise_states(self.np_random, initial_state)
        for b in range(self.n_bridges):
            self.cb = b
            for c in range(self.n_categories):
                self.cc = c
                for e in range(self.network[b, c]):
                    self.ci = e
                    self._transition(0)
                det.update_category(b, c)
            det.update_bridge(b)
        det.update_network()
        self.cb, self.cc, self.ci = 0, self._default_category(), 0
        self.ec = self.network[self.cb, self.cc]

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
        if self.level == 'network':
            return self.network_action_discrete(action) if self.discrete_actions else self.network_action(action)
        if self.level == 'bridge':
            return self.bridge_action_discrete(action) if self.discrete_actions else self.bridge_action(action)
        if self.level == 'category':
            return self.cat_action_discrete(action) if self.discrete_actions else self.cat_action(action)
        return self.elem_action_discrete(action) if self.discrete_actions else self.elem_action(action)

    def _obs(self, observation):
        return np.asarray(observation, dtype=np.float32)

    def _get_info(self):
        return {'year': self.current_year, **self.metrics.info(self.current_year),
                'budget': float(self.budget.available)}

    def _advance_year(self, cost):
        """Budget transition and time increment, called once per agent step."""
        self.budget.update(self.current_year, cost)
        self.current_year += 1
        self.deterioration.advance_year()
        self.interventions.new_year()
        self.rewards.new_year()

    """ Hierarchy of actions ########################################################################################################"""

    def network_action(self, goal):
        det = self.deterioration
        reward = 0
        state = self.state_network_prep(goal, 1)
        new_goal = copy.copy(goal)
        bridge_cond = det.b_cs[:, 0] if self.deterministic_model else det.b_Ex[:, 0]
        for b in np.argsort(bridge_cond):      # from the worst to the best bridge
            self.cb = b
            goal_bridge = self.goal_network_to_bridge(new_goal)
            bridge_state, _ = det.bridge_state(b, self.deterministic_model)
            bridge_reward = self.bridge_action(goal_bridge)[2]
            worst_cat = int(np.argmin(det.c_cs[b, :, 0] if self.deterministic_model else det.c_Ex[b, :, 0]))
            reward += bridge_reward + self.rewards.shutdown_penalty(worst_cat, bridge_state, replacement=False)
            det.update_network()
            state_one_bridge_update, _ = det.network_state(self.deterministic_model)
            new_goal = self.goal_transition(state, goal, state_one_bridge_update)
        self._advance_year(reward)
        next_state = self.state_network_prep(goal, 0)
        return state, goal, reward, next_state

    def network_action_discrete(self, action):
        goal = 0
        if action != 0:
            goal = self.experts.agent_high_lvl_bridge(self.state_network_prep(0, 0))
        return self.network_action(goal)

    def bridge_action(self, goal):
        det = self.deterioration
        reward = 0
        state = self.state_bridge_prep(goal, 1)
        new_goal = copy.copy(goal)
        cat_cond = det.c_cs[self.cb, :, 0] if self.deterministic_model else det.c_Ex[self.cb, :, 0]
        state_sum = np.sum(cat_cond)
        for c in np.argsort(cat_cond):         # from the worst to the best category
            self.cc = c
            self.ec = self.network[self.cb, self.cc]
            goal_cat = self.goal_bridge_to_category(new_goal, state_sum)
            reward += self.cat_action(goal_cat)[2]
            det.update_bridge(self.cb)
            state_one_cat_update, _ = det.bridge_state(self.cb, self.deterministic_model)
            new_goal = self.goal_transition(state, goal, state_one_cat_update)
        if self.level == 'bridge':
            self._advance_year(reward)
        next_state = self.state_bridge_prep(goal, 0)
        return state, goal, reward, next_state

    def bridge_action_discrete(self, action):
        goal = 0
        if action != 0:
            goal = self.experts.agent_high_lvl_bridge(self.state_bridge_prep(0, 0))
        return self.bridge_action(goal)

    def cat_action(self, goal):
        det = self.deterioration
        reward = 0
        state = self.state_category_prep(goal, 1)       # start of the year: reference of the goal
        latest = state.copy()                            # category state after the latest element
        new_goal = copy.copy(goal)
        n_e = self.network[self.cb, self.cc]
        self.ec = n_e   # a new inspection campaign starts for each category
        src = det.cs if self.deterministic_model else det.e_Ex
        for e in np.argsort(src[self.cb, self.cc, 0:n_e, 0]):   # from the worst to the best element
            self.ci = e
            if new_goal == 0:
                action = 0
            else:
                state_element = det.element_state(self.cb, self.cc, self.ci, self.deterministic_model)
                if self.include_budget:
                    state_element = np.append(state_element, [self.budget.priority, self.budget.available])
                action = max(self.experts.agent_element_lvl(state_element, self.cc), 1)
            elem_reward = self.elem_action(action)[2]
            det.update_category(self.cb, self.cc)
            reward += elem_reward + self.rewards.shutdown_penalty(self.cc, latest)
            state_one_elem_update, _ = det.category_state(self.cb, self.cc, self.deterministic_model,
                                                          variability=False)
            # remaining goal: distance to the target (start of the year + goal * 75), as at the bridge and
            # network levels. In v1 it was measured from the previous element's state, so only the
            # last element's improvement counted and large categories never met their goal.
            new_goal = self.goal_transition(state, goal, state_one_elem_update)
            latest[0:len(state_one_elem_update)] = state_one_elem_update
        if self.level == 'category':
            self._advance_year(reward)
        next_state = self.state_category_prep(goal, 0)
        return state, goal, reward, next_state

    def cat_action_discrete(self, action):
        goal = 0
        if action != 0:
            goal = self.experts.agent_high_lvl(self.state_category_prep(0, 0), self.cc)
        return self.cat_action(goal)

    def elem_action(self, action):
        det = self.deterioration
        b = self.cb
        if self.level == 'element':
            self.cc = self.selected_cat
            state = self.state_element_prep()
        else:
            state = None
        c, e = self.cc, self.ci
        src = det.cs if self.deterministic_model else det.e_Ex
        self.metrics.check_action(c, src[b, c, e, 0], src[b, c, e, 1], action)
        self._transition(action)
        self.ec = self.ec - 1
        self.interventions.count(b, c, e, action)
        cond, speed = src[b, c, e, 0], src[b, c, e, 1]
        self.metrics.check_criticality(c, cond)
        reward = self.rewards.element_reward(c, action, cond, speed,
                                             budget_exhausted=self.budget.available < 0,
                                             limit_exceeded=self.interventions.limit_exceeded(
                                                 b, c, e, self._action_limit_scale()))
        next_state = None
        if self.level == 'element':
            self._advance_year(reward)
            next_state = self.state_element_prep()
        return state, action, reward, next_state

    def elem_action_discrete(self, action):
        if action != 0:
            goal = self.experts.agent_one_element_lvl(self.state_element_prep(), self.cc)
            action = self.interventions.goal_to_action_index(goal, self.cc, self.deterministic_model)
        return self.elem_action(action)

    def _transition(self, action):
        """Apply ``action`` to the current element: true state, inspection and estimated state."""
        b, c, e = self.cb, self.cc, self.ci
        rng = self.np_random
        det, interventions = self.deterioration, self.interventions
        # the same effectiveness scales the true and the estimated effect of this intervention
        alpha = interventions.effectiveness(b, c, e, action)
        int_noise = np.zeros(3)
        if 0 < action < 4:
            int_noise = interventions.sample_true_effect(rng, c, action, alpha)
        det.true_transition(rng, b, c, e, action, int_noise)
        interventions.record_history(b, c, e, action)        # in both observation modes
        if not self.deterministic_model:
            new_campaign = self.ec == self.network[b, c] or self.level == 'element'
            self.inspections.inspect(rng, b, c, e, det.cs[b, c, e, 0], self.current_year, new_campaign)
            int_mu, int_Sigma, Q_int = interventions.estimated_effect(c, action, alpha)
            y, obs_var = self.inspections.observation(c, e)
            det.estimate_transition(b, c, e, action, int_mu, int_Sigma, Q_int, y, obs_var)

    def _action_limit_scale(self):
        if self.level == 'network':
            return self.network[self.cb, self.cc] * self.n_categories * self.n_bridges
        if self.level == 'bridge':
            return self.network[self.cb, self.cc] * self.n_categories
        if self.level == 'category':
            return self.network[self.cb, self.cc]
        return self.total_years / 100

    """ Goals ########################################################################################################"""

    def goal_bridge_to_category(self, goal, state_sum):
        """Share of the bridge goal assigned to the current category."""
        cat_cond = self.deterioration.condition('category', self.deterministic_model, self.cb, self.cc)
        target = self.deterioration.max_cond if goal == 1 else self.params.b_min_functional_state[0]
        n_c = self.n_categories
        return max((target - cat_cond) / (target * n_c - state_sum) * goal * n_c, 0)

    def goal_network_to_bridge(self, goal):
        """Share of the network goal assigned to the current bridge, proportional to its deficit with
        respect to the max. condition (the shares of all bridges sum to ``goal * n_bridges``)."""
        det = self.deterioration
        bridge_cond = det.b_cs[:, 0] if self.deterministic_model else det.b_Ex[:, 0]
        deficit = np.maximum(det.max_cond - bridge_cond, 0)
        share = deficit[self.cb] / deficit.sum() if deficit.sum() > 0 else 1 / self.n_bridges
        return float(share * goal * self.n_bridges)

    @staticmethod
    def goal_transition(state, goal, next_state, goal_dim=0):
        # max(next_goal, 0) to avoid negative goals; min(next_goal, goal) to avoid actions due to deterioration
        return min(max((state[goal_dim] + goal * 75 - next_state[goal_dim]) / 75, 0), goal)

    def expert_action(self, state):
        """Action of the built-in expert for the current level (action index at the element level, goal
        otherwise; 0/1 with ``discrete_actions``)."""
        if self.discrete_actions:
            if self.level == 'element':
                return self.experts.agent_element_lvl_discrete(state, self.cc)
            return self.experts.agent_high_lvl_discrete(state)
        if self.level == 'element':
            return self.experts.agent_element_lvl(state, self.cc)
        if self.level == 'category':
            return self.experts.agent_high_lvl(state, self.cc)
        return self.experts.agent_high_lvl_bridge(state)   # bridge and network levels

    """ Observations ########################################################################################################"""

    def assemble_state(self, state, kind, variability=None, per_bridge=None):
        """Observation of an element / category / bridge / the network from its [condition, speed]."""
        if kind == 'network':
            state = np.concatenate([state, [variability], per_bridge])
        elif kind == 'element' and self.extended_obs:
            std = self.deterioration.element_condition_std(self.cb, self.cc, self.ci, self.deterministic_model)
            state = np.append(state, [std, self.interventions.years_since_last_action(),
                                      self.total_years - self.current_year])
        elif kind in ('category', 'bridge'):
            state = np.append(state, variability)
        if self.include_budget:
            state = np.append(state, [self.budget.priority, self.budget.available])
        return state

    def state_element_prep(self):
        return self.assemble_state(self.deterioration.element_state(self.cb, self.cc, self.ci,
                                                                    self.deterministic_model), 'element')

    def state_category_prep(self, goal, compatibility_check):
        det = self.deterioration
        if compatibility_check:
            cond = det.condition('category', self.deterministic_model, self.cb, self.cc)
            self.metrics.check_goal('category', cond, goal, det.max_cond)
        state, variability = det.category_state(self.cb, self.cc, self.deterministic_model)
        return self.assemble_state(state, 'category', variability)

    def state_bridge_prep(self, goal, compatibility_check):
        det = self.deterioration
        if compatibility_check:
            cond = det.condition('bridge', self.deterministic_model, self.cb)
            self.metrics.check_goal('bridge', cond, goal, det.max_cond)
        state, variability = det.bridge_state(self.cb, self.deterministic_model)
        return self.assemble_state(state, 'bridge', variability)

    def state_network_prep(self, goal, compatibility_check):
        det = self.deterioration
        if compatibility_check:
            self.metrics.check_goal('network', det.condition('network', self.deterministic_model), goal, det.max_cond)
        state, variability = det.network_state(self.deterministic_model)
        per_bridge = np.concatenate([det.bridge_state(b, self.deterministic_model)[0] for b in range(self.n_bridges)])
        return self.assemble_state(state, 'network', variability, per_bridge)

    """ Rendering / evaluation ########################################################################################################"""

    def _record_frame(self, goal):
        ex, var, true = self.deterioration.level_state(self.level, False, self.cb, self.cc, self.ci)
        y, R = np.nan, np.nan
        if self.level == 'element':
            y, obs_var = self.inspections.observation(self.cc, self.ci)
            R = np.nan if obs_var is None else obs_var
        self.renderer.record(self.current_year, goal, ex, var, true, y, R)

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() called without a render_mode; pass render_mode='human' or 'rgb_array'.")
            return None
        return self.renderer.render()

    def close(self):
        self.renderer.close()

    def test_env(self, episodes_num, plot=True, save_dir='.'):
        """Evaluate the built-in expert decision maker, see :func:`evaluation.evaluate_expert`."""
        return evaluate_expert(self, episodes_num, plot=plot, save_dir=save_dir)


# backwards compatible name (v1)
infra_planner = InfraPlannerEnv
