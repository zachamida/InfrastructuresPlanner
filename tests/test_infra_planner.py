import numpy as np
import pytest
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

import InfrastructuresPlanner
from InfrastructuresPlanner.envs import CATEGORY_NAMES, InfraParameters, InfraPlannerEnv
from InfrastructuresPlanner.envs import decision_makers
from InfrastructuresPlanner.envs.utils import (SpaceTransformation, StateConstraints,
                                               truncated_std_normal_moments)

LEVELS = [0, 1, 2, 3]
THREE_BRIDGES = InfraParameters(network=[[2, 2, 3, 2, 4, 3], [2, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1]])
CONFIGS = [
    dict(infra_lvl=0),
    dict(infra_lvl=1),
    dict(infra_lvl=2),
    dict(infra_lvl=0, discrete_actions=True),
    dict(infra_lvl=1, discrete_actions=True),
    dict(infra_lvl=2, discrete_actions=True),
    dict(infra_lvl=1, include_budget=True),
    dict(infra_lvl=0, include_budget=True, extended_obs=True),
    dict(infra_lvl=2, deterministic_model=True),
    dict(infra_lvl=0, selected_cat=5, fixed_start=True),
    dict(infra_lvl=3),
    dict(infra_lvl=3, discrete_actions=True),
    dict(infra_lvl=3, include_budget=True),
    dict(infra_lvl=3, params=THREE_BRIDGES),
]


def config_id(kwargs):
    return ",".join(f"{a}={b}" if a != "params" else f"network={b.network.shape}" for a, b in kwargs.items())


def rollout(env, seed=0, max_steps=None):
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    observations, rewards = [obs], []
    steps = 0
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        observations.append(obs)
        rewards.append(reward)
        steps += 1
        if terminated or truncated or (max_steps and steps >= max_steps):
            return np.array(observations), np.array(rewards), terminated, truncated, info


# ----------------------------------------------------------------------------- API / packaging

def test_version():
    assert InfrastructuresPlanner.__version__ == "2.0.1"


@pytest.mark.parametrize("env_id,level", [("InfraPlanner-v2", 0), ("InfraPlanner-Element-v2", 0),
                                          ("InfraPlanner-Category-v2", 1), ("InfraPlanner-Bridge-v2", 2),
                                          ("InfraPlanner-Network-v2", 3)])
def test_registered_ids(env_id, level):
    env = gym.make(env_id)
    assert env.unwrapped.infra_lvl == level
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.step(env.action_space.sample())
    env.close()


@pytest.mark.parametrize("kwargs", CONFIGS, ids=config_id)
def test_check_env(kwargs):
    check_env(InfraPlannerEnv(**kwargs), skip_render_check=True)


def test_works_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = InfraPlannerEnv()
    env.reset(seed=0)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        InfraPlannerEnv(infra_lvl=4)
    with pytest.raises(ValueError):
        InfraParameters(network=[[2, 2, 2]])            # one entry per structural category required
    with pytest.raises(ValueError):
        InfraParameters(network=[[2, 2, 0, 2, 2, 2]])   # every category needs an element
    with pytest.raises(ValueError):
        InfraPlannerEnv(infra_lvl=1, extended_obs=True)
    with pytest.raises(ValueError):
        InfraPlannerEnv(render_mode="ascii")


# ----------------------------------------------------------------------------- spaces

def test_action_spaces():
    assert InfraPlannerEnv(infra_lvl=0).action_space == spaces.Discrete(5)
    for lvl in (1, 2, 3):
        space = InfraPlannerEnv(infra_lvl=lvl).action_space
        assert isinstance(space, spaces.Box) and space.shape == (1,)
        assert space.low[0] == 0 and space.high[0] == 1
    for lvl in LEVELS:
        assert InfraPlannerEnv(infra_lvl=lvl, discrete_actions=True).action_space == spaces.Discrete(2)


def test_invalid_discrete_action_raises():
    env = InfraPlannerEnv(infra_lvl=0)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(5)


@pytest.mark.parametrize("kwargs", CONFIGS, ids=config_id)
def test_observations_stay_in_space(kwargs):
    env = InfraPlannerEnv(**kwargs)
    observations, rewards, *_ = rollout(env, seed=3)
    assert observations.shape[1:] == env.observation_space.shape
    assert all(env.observation_space.contains(o) for o in observations)
    assert np.all(np.isfinite(rewards))


def test_observation_shapes():
    assert InfraPlannerEnv(infra_lvl=0).observation_space.shape == (2,)
    assert InfraPlannerEnv(infra_lvl=1).observation_space.shape == (3,)
    assert InfraPlannerEnv(infra_lvl=2).observation_space.shape == (3,)
    assert InfraPlannerEnv(infra_lvl=0, extended_obs=True).observation_space.shape == (5,)
    assert InfraPlannerEnv(infra_lvl=1, include_budget=True).observation_space.shape == (5,)
    assert InfraPlannerEnv(infra_lvl=3).observation_space.shape == (3 + 2 * 2,)
    assert InfraPlannerEnv(infra_lvl=3, params=THREE_BRIDGES).observation_space.shape == (3 + 2 * 3,)


# ----------------------------------------------------------------------------- episode handling

@pytest.mark.parametrize("level", LEVELS)
def test_truncation_at_horizon(level):
    env = InfraPlannerEnv(infra_lvl=level, total_years=30)
    observations, rewards, terminated, truncated, info = rollout(env)
    assert truncated and not terminated
    assert len(rewards) == 29          # reset() simulates year 0 -> 1
    assert info["year"] == 30
    with pytest.raises(RuntimeError):
        env.step(env.action_space.sample())
    env.reset(seed=1)                  # reset makes the env usable again
    env.step(env.action_space.sample())


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        InfraPlannerEnv().step(0)


# ----------------------------------------------------------------------------- seeding

@pytest.mark.parametrize("level", LEVELS)
def test_same_seed_same_episode(level):
    a = rollout(InfraPlannerEnv(infra_lvl=level), seed=7, max_steps=15)
    b = rollout(InfraPlannerEnv(infra_lvl=level), seed=7, max_steps=15)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_different_seeds_differ():
    env = InfraPlannerEnv()
    assert not np.array_equal(env.reset(seed=1)[0], env.reset(seed=2)[0])


def test_fixed_seed_replays_episodes():
    env = InfraPlannerEnv(fixed_seed=True)
    first = env.reset()[0]
    for _ in range(3):
        np.testing.assert_array_equal(env.reset()[0], first)


def test_global_numpy_rng_untouched():
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    env = InfraPlannerEnv(infra_lvl=1)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert np.random.rand() == expected


def test_starting_state_resampled_each_episode():
    env = InfraPlannerEnv()
    means = set()
    for s in range(10):
        env.reset(seed=s)
        means.add(float(env.x_init[0, 0]))
    assert len(means) > 1


# ----------------------------------------------------------------------------- dynamics / rewards regressions

def test_bridge_level_maintains_every_category():
    env = InfraPlannerEnv(infra_lvl=2)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([1.0], dtype=np.float32))
    per_category = env.interventions.counts[0, :, :, 1:].sum(axis=(1, 2))
    assert np.all(per_category[:env.n_categories] > 0), per_category


@pytest.mark.parametrize("cat", range(len(CATEGORY_NAMES)))
def test_category_specific_parameters(cat):
    env = InfraPlannerEnv(infra_lvl=0, selected_cat=cat)
    env.reset(seed=0)
    assert env.cc == cat
    env.step(0)
    # the selected category is the one being simulated and controlled
    assert env.interventions.counts[0, cat, 0, 0] > 0
    assert env.interventions.counts.sum() == env.interventions.counts[0, cat, 0].sum()


def test_budget_is_float_and_tracks_costs():
    env = InfraPlannerEnv(infra_lvl=0, include_budget=True)
    env.reset(seed=0)
    budget = env.budget
    assert budget.x.dtype == np.float64
    budget.x = np.array([5.0, 0.0, 0.0])
    budget.fund_priority[:3] = [1.0, 0.0, 1.0]         # funded in year 1 only
    budget.update(0, cost=-0.3)
    np.testing.assert_allclose(budget.available, 4.7)
    budget.update(1, cost=-0.5)
    income = budget.budget * budget.priority
    np.testing.assert_allclose(budget.available, 4.7 - 0.5 + income)
    budget.update(2, cost=0.0)                         # income is not carried over to the next year
    np.testing.assert_allclose(budget.available, 4.7 - 0.5 + income)


def test_element_step_cost_reaches_budget():
    env = InfraPlannerEnv(infra_lvl=0, include_budget=True)
    env.reset(seed=0)
    env.budget.fund_priority[:] = 1.0                  # no income
    before = env.budget.available
    _, reward, *_ = env.step(4)
    assert reward < 0
    np.testing.assert_allclose(env.budget.available, before + reward)


def test_category_variability_ignores_padding_slots():
    env = InfraPlannerEnv(infra_lvl=1)
    obs, _ = env.reset(seed=0)
    n_e = env.network[0, 0]
    assert n_e < env.network.max()
    np.testing.assert_allclose(obs[2], np.std(env.deterioration.e_Ex[0, 0, :n_e, 0]), rtol=1e-6)


def test_no_numerical_breakdown():
    env = InfraPlannerEnv(infra_lvl=2)
    for seed in range(3):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        done = False
        while not done:
            _, _, _, done, _ = env.step(env.action_space.sample())
            assert not np.isnan(env.deterioration.e_Ex).any()
            assert np.all(env.deterioration.e_Var[..., 1, 1] >= -1e-10)


# ----------------------------------------------------------------------------- utilities

def test_space_transformation_roundtrip():
    st = SpaceTransformation(4, 100, 25)
    y = np.linspace(26, 99, 200)
    y_tr, _ = st.original_to_transformed(y)
    np.testing.assert_allclose(st.transformed_to_original(y_tr), y, atol=1e-6)
    assert np.ndim(st.transformed_to_original(np.float64(st.mid))) == 0


@pytest.mark.parametrize("speed_mean", [0.05, 0.47, -0.2])
def test_state_constraints_stable(speed_mean):
    sc = StateConstraints()
    sc.d = np.array([-0.0156, 0.0])
    mu = np.array([60.0, speed_mean, -0.001, 0, 0, 0])
    var = np.diag([2.0, 0.047 ** 2, 1e-4, 1e-6, 1e-6, 1e-6])
    mu_new, var_new = sc.state_constraints(mu, var)
    assert np.all(np.isfinite(mu_new)) and np.all(np.isfinite(var_new))
    assert sc.d[0] - 1e-9 <= mu_new[1] <= sc.d[1] + 1e-9
    assert np.all(np.linalg.eigvalsh(var_new) >= -1e-12)


def test_truncated_normal_moments():
    from scipy.stats import truncnorm
    for a, b in [(-3.0, 1.0), (-0.5, 0.5), (0.2, 2.5), (-6.0, -1.0), (1.0, np.inf), (-np.inf, 0.3), (-300.0, 1.7)]:
        mean, var = truncated_std_normal_moments(a, b)
        ref_mean, ref_var = truncnorm.stats(a, b, moments="mv")
        np.testing.assert_allclose([mean, var], [ref_mean, ref_var], rtol=1e-12, atol=1e-15)
    assert truncated_std_normal_moments(-np.inf, np.inf) == pytest.approx((0.0, 1.0))
    assert truncated_std_normal_moments(0.0, np.inf) == pytest.approx((np.sqrt(2 / np.pi), 1 - 2 / np.pi))
    # far tail, where the textbook expressions fail (reference: 50-digit arithmetic)
    mean, var = truncated_std_normal_moments(40.0, np.inf)
    assert mean == pytest.approx(40.024968847207263723, rel=1e-13)
    assert var == pytest.approx(0.0006226683785913887735, rel=1e-6)
    assert truncated_std_normal_moments(-np.inf, -40.0)[0] == pytest.approx(-mean, rel=1e-15)   # mirror
    assert truncated_std_normal_moments(2.0, 2.0005) == pytest.approx((2.00025, 0.0005 ** 2 / 12))  # ~uniform


def test_max_condition_cache():
    env = InfraPlannerEnv(infra_lvl=0, total_years=30)
    env.reset(seed=0)
    det = env.deterioration
    for action in (0, 0, 4, 0, 2, 0):                       # the max. condition decays, a replacement resets it
        env.step(action)
        assert det.max_cond_transformed() == det.ST.original_to_transformed(det.max_cond)[0]
    state, variability = det.category_state(0, 0, False, variability=False)
    assert variability is None and np.all(state == det.category_state(0, 0, False)[0])


# ----------------------------------------------------------------------------- experts, agents, rendering

@pytest.mark.parametrize("kwargs", [dict(infra_lvl=0), dict(infra_lvl=1), dict(infra_lvl=2),
                                    dict(infra_lvl=2, discrete_actions=True), dict(infra_lvl=3)])
def test_expert_evaluation_runs(kwargs, tmp_path):
    env = InfraPlannerEnv(**kwargs, total_years=40)
    results = env.test_env(episodes_num=2, plot=True, save_dir=str(tmp_path))
    assert np.isfinite(results["mean_cost"])
    assert 0 <= results["compatibility"] <= 1
    assert (tmp_path / "test_policy_multi.png").exists()


def test_extended_observation():
    env = InfraPlannerEnv(infra_lvl=0, extended_obs=True, total_years=50)
    obs, _ = env.reset(seed=0)
    assert obs[4] == 49                       # years remaining
    obs, *_ = env.step(3)
    assert obs[3] == 0                        # an intervention was just applied
    obs, *_ = env.step(0)
    assert obs[3] == 1
    assert obs[2] > 0                         # condition std


def test_render_rgb_array():
    env = InfraPlannerEnv(render_mode="rgb_array")
    env.reset(seed=0)
    for _ in range(3):
        env.step(0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


def test_pretrained_agents_require_torch(monkeypatch):
    monkeypatch.setattr(decision_makers, "torch_available", lambda: False)
    with pytest.raises(ImportError):
        InfraPlannerEnv(infra_lvl=1, pretrained_agents=True)


def test_pretrained_agents_load_and_act():
    pytest.importorskip("torch")
    env = InfraPlannerEnv(infra_lvl=1, pretrained_agents=True)
    env.reset(seed=0)
    actions = {env.experts.evaluate_agent(np.array([c, s]), cc)
               for c in (30, 60, 90) for s in (-2.5, -0.2) for cc in range(6)}
    assert actions <= set(range(5)) and len(actions) > 1
    assert env.experts.evaluate_agent_bridge(np.array([60.0, -0.5, 5.0])) in (0, 1)
    env.step(np.array([1.0], dtype=np.float32))


# ----------------------------------------------------------------------------- network level

def test_network_level_maintains_every_bridge():
    env = InfraPlannerEnv(infra_lvl=3, params=THREE_BRIDGES)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([1.0], dtype=np.float32))
    per_bridge = env.interventions.counts[..., 1:].sum(axis=(1, 2, 3))
    assert np.all(per_bridge > 0), per_bridge


def test_network_goal_zero_means_no_intervention():
    env = InfraPlannerEnv(infra_lvl=3)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([0.0], dtype=np.float32))
    assert env.interventions.counts[..., 1:].sum() == 0


def test_network_observation_layout():
    env = InfraPlannerEnv(infra_lvl=3, params=THREE_BRIDGES)
    obs, _ = env.reset(seed=0)
    det = env.deterioration
    np.testing.assert_allclose(obs[:2], det.network_state(False)[0], rtol=1e-6)
    for b in range(3):
        np.testing.assert_allclose(obs[3 + 2 * b: 5 + 2 * b], det.bridge_state(b, False)[0], rtol=1e-6)


def test_network_goal_shares_sum_to_network_goal():
    env = InfraPlannerEnv(infra_lvl=3, params=THREE_BRIDGES)
    env.reset(seed=0)
    shares = []
    for b in range(3):
        env.cb = b
        shares.append(env.goal_network_to_bridge(0.4))
    np.testing.assert_allclose(sum(shares), 0.4 * 3)
    worst = int(np.argmin(env.deterioration.b_Ex[:, 0]))
    assert shares[worst] == max(shares)


# ----------------------------------------------------------------------------- modules

def test_intervention_history_and_counts():
    env = InfraPlannerEnv()
    env.reset(seed=0)
    iv = env.interventions
    iv.reset()
    iv.record_history(0, 0, 0, 2)
    assert iv.history[0, 0, 0, 2] == 0 and iv.history[0, 0, 0, 1] == env.total_years
    iv.record_history(0, 0, 0, 0)
    assert iv.history[0, 0, 0, 2] == 1
    iv.record_history(0, 0, 0, 4)                       # a replacement resets the history
    assert np.all(iv.history[0, 0, 0] == env.total_years)
    for _ in range(3):
        iv.count(0, 0, 0, 1)
    assert iv.counts[0, 0, 0, 1] == 3
    assert not iv.limit_exceeded(0, 0, 0, scale=1)
    iv.counts[0, 0, 0, 4] = 3
    assert iv.limit_exceeded(0, 0, 0, scale=1)


def test_goal_to_action_index_is_monotonic():
    iv = InfraPlannerEnv().interventions
    actions = [iv.goal_to_action_index(g, 0, False) for g in np.linspace(0, 1, 50)]
    assert actions[0] == 0 and actions[-1] == 4 and actions == sorted(actions)


def test_inspection_schedule():
    env = InfraPlannerEnv(infra_lvl=0)
    env.reset(seed=0)
    insp, rng = env.inspections, np.random.default_rng(0)
    freq = insp.inspection_frq[0]
    for year in range(1, 13):
        insp.inspect(rng, 0, 0, 0, 60.0, year, new_campaign=True)
        inspected = not np.isnan(insp.observation(0, 0)[0])
        assert inspected == (year == 1 or year % freq == 0)


def _inspection_years(env, years=13):
    """Years in which element (0, 0, 0) is inspected, with the schedule of ``env`` after reset."""
    insp, rng = env.inspections, np.random.default_rng(0)
    out = []
    for year in range(1, years):
        insp.inspect(rng, 0, 0, 0, 60.0, year, new_campaign=True)
        if not np.isnan(insp.observation(0, 0)[0]):
            out.append(year)
    return out


def test_default_inspection_interval_is_three_years():
    params = InfraParameters()
    assert params.inspection_interval == (3, 3)
    env = InfraPlannerEnv(infra_lvl=3)
    env.reset(seed=0)
    assert np.all(env.inspections.inspection_frq == 3)
    assert _inspection_years(env) == [1, 3, 6, 9, 12]


def test_custom_inspection_interval():
    env = InfraPlannerEnv(infra_lvl=2, params=InfraParameters(inspection_interval=5))
    env.reset(seed=0)
    assert _inspection_years(env) == [1, 5, 10]
    # a range (inclusive): each bridge draws its own interval at reset
    params = InfraParameters(network=[[2, 2, 3, 2, 4, 3]] * 40, inspection_interval=(2, 4))
    env = InfraPlannerEnv(infra_lvl=3, params=params)
    drawn = set()
    for seed in range(3):
        env.reset(seed=seed)
        drawn |= set(env.inspections.inspection_frq.tolist())
    assert drawn == {2, 3, 4}


def test_inspector_pool_parameters():
    env = InfraPlannerEnv(params=InfraParameters(n_inspectors=10, inspector_error_std=(0.5, 0.5)))
    env.reset(seed=0)
    assert env.inspections.inspector_std.shape == (10, 2)
    np.testing.assert_allclose(env.inspections.inspector_std[:, 1], 0.5)


@pytest.mark.parametrize("kwargs", [dict(inspection_interval=0), dict(inspection_interval=2.5),
                                    dict(inspection_interval=(4, 2)), dict(inspection_interval=(1, 2, 3)),
                                    dict(n_inspectors=2), dict(inspector_error_std=(0, 1)),
                                    dict(inspector_error_std=(3, 1))])
def test_invalid_inspection_parameters(kwargs):
    with pytest.raises(ValueError):
        InfraParameters(**kwargs)


def test_category_aggregation_matches_elements():
    env = InfraPlannerEnv(infra_lvl=1)
    env.reset(seed=0)
    det = env.deterioration
    n_e = env.network[0, 2]
    np.testing.assert_allclose(det.c_Ex[0, 2], det.e_Ex[0, 2, :n_e, 0:3].mean(axis=0))
    np.testing.assert_allclose(det.c_cs[0, 2], det.cs[0, 2, :n_e].mean(axis=0))


def test_reward_model_penalties():
    rewards = InfraPlannerEnv().rewards
    rewards.reset()
    assert rewards.shutdown_penalty(0, [90.0, -0.1]) == 0
    assert rewards.shutdown_penalty(0, [30.0, -0.1]) < -1
    assert rewards.element_reward(0, 0, 80.0, -0.1, False, False) == 0
    assert rewards.element_reward(0, 0, 40.0, -0.1, False, False) < 0     # critical element


def test_custom_parameters_are_used():
    params = InfraParameters(network=[[1, 1, 1, 1, 1, 1]], max_budget=2, min_budget=1)
    env = InfraPlannerEnv(infra_lvl=2, include_budget=True, params=params)
    env.reset(seed=0)
    assert env.deterioration.cs.shape[:3] == (1, 6, 1)
    assert 1 <= env.budget.budget <= 2


def test_later_bridge_with_larger_categories():
    # regression: the inspection buffer was sized from the first bridge only
    params = InfraParameters(network=[[1, 1, 1, 1, 1, 1], [5, 3, 4, 2, 4, 2]])
    for level in (2, 3):
        env = InfraPlannerEnv(infra_lvl=level, params=params, total_years=6)
        observations, rewards, *_ = rollout(env)
        assert np.all(np.isfinite(rewards))


# ----------------------------------------------------------------------------- intervention model and estimator

def test_estimated_effect_uses_the_covariance_of_the_action():
    iv = InfraPlannerEnv().interventions
    params = InfraParameters()
    for a in (1, 2, 3):
        mu, sigma, _ = iv.estimated_effect(0, a)
        tabulated = params.int_var[a - 1]
        np.testing.assert_allclose(sigma, (tabulated + tabulated.T) / 2)
        assert np.all(np.linalg.eigvalsh(sigma) > 0)                     # a valid covariance
        mu_scaled, sigma_scaled, _ = iv.estimated_effect(0, a, alpha=(0.5, 0.2))
        D = np.diag([0.5, 0.2, 1.0])
        np.testing.assert_allclose(mu_scaled, D @ mu)
        np.testing.assert_allclose(sigma_scaled, D @ sigma @ D)


def test_effectiveness_depends_on_the_years_since_the_last_application():
    env = InfraPlannerEnv()
    env.reset(seed=0)
    iv = env.interventions
    iv.reset()
    assert iv.effectiveness(0, 0, 0, 2) == (1.0, 1.0)                     # first application
    assert iv.effectiveness(0, 0, 0, 4) == (1.0, 1.0)                     # replacement
    iv.record_history(0, 0, 0, 2)                                        # action 2 applied this year
    condition_curve, speed_curve = iv.CDF[0, 1][0], iv.CDF[0, 4][0]
    for years in range(1, 16):                                           # half-year steps: 2 points per year
        assert iv.effectiveness(0, 0, 0, 2) == (condition_curve[2 * years], speed_curve[2 * years])
        iv.record_history(0, 0, 0, 0)                                    # one more year without maintenance
    assert iv.effectiveness(0, 0, 0, 1) == (1.0, 1.0)                     # other actions are unaffected


def test_service_life_step_parameter():
    env = InfraPlannerEnv(params=InfraParameters(service_life_step=1.0))
    env.reset(seed=0)
    iv = env.interventions
    iv.reset()
    iv.record_history(0, 0, 0, 2)
    for _ in range(3):
        iv.record_history(0, 0, 0, 0)
    assert iv.effectiveness(0, 0, 0, 2)[0] == iv.CDF[0, 1][0][4]          # 4 years, yearly points
    with pytest.raises(ValueError):
        InfraParameters(service_life_step=0)


def test_true_and_estimated_effects_share_the_effectiveness(monkeypatch):
    env = InfraPlannerEnv(infra_lvl=1)
    env.reset(seed=0)
    iv = env.interventions
    seen_true, seen_estimated = [], []
    sample_true, estimate = iv.sample_true_effect, iv.estimated_effect
    monkeypatch.setattr(iv, "sample_true_effect",
                        lambda rng, c, a, alpha: (seen_true.append(alpha), sample_true(rng, c, a, alpha))[1])
    monkeypatch.setattr(iv, "estimated_effect",
                        lambda c, a, alpha: (seen_estimated.append((a, alpha)), estimate(c, a, alpha))[1])
    for _ in range(20):
        env.step(np.array([1.0], dtype=np.float32))
    assert seen_true and [alpha for a, alpha in seen_estimated if 0 < a < 4] == seen_true
    assert any(alpha != (1.0, 1.0) for alpha in seen_true)              # repeated maintenance is less effective


def test_history_is_recorded_in_deterministic_mode():
    env = InfraPlannerEnv(infra_lvl=1, deterministic_model=True)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([1.0], dtype=np.float32))
    history = env.interventions.history[0, 0, :env.network[0, 0], 1:4]
    assert np.any(history < env.total_years)


def test_speed_constraint_bound_is_local_to_each_update():
    env = InfraPlannerEnv(infra_lvl=2)
    valid = np.arange(env.network.max()) < env.network[0][:, None]
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, _, done, _ = env.step(env.expert_action(obs))
            assert env.deterioration.e_Var[0][valid][:, 1, 1].min() > 1e-6     # no collapsed speed variance
        np.testing.assert_array_equal(env.deterioration.SC.d, [-50.0, 0.0])   # default bounds untouched


# ----------------------------------------------------------------------------- category goals

def test_category_goal_counts_the_improvement_since_the_start_of_the_year():
    # 200 beams, goal +3.75 points on their mean: with the v1 rule every beam was maintained, because only the
    # improvement of the last maintained element was compared with the goal
    env = InfraPlannerEnv(infra_lvl=1, total_years=10, params=InfraParameters(network=[[200, 2, 3, 2, 4, 3]]))
    obs, _ = env.reset(seed=5)
    next_obs, *_ = env.step([0.05])
    maintained = env.interventions.counts[0, 0, :, 1:4].sum()
    assert 0 < maintained < 100
    assert next_obs[0] >= obs[0] + 0.05 * 75                    # the goal is met


def test_maintenance_rate_does_not_grow_with_bridge_size():
    def rate(network, seed, years=100):
        env = InfraPlannerEnv(infra_lvl=2, total_years=years, params=InfraParameters(network=network))
        obs, _ = env.reset(seed=seed)
        truncated = False
        while not truncated:
            obs, _, _, truncated, _ = env.step(env.expert_action(obs))
        return env.interventions.counts[0, ..., 1:4].sum() / np.sum(network) / years
    small = np.mean([rate([[2, 2, 3, 2, 4, 3]], s) for s in range(2)])
    large = np.mean([rate([[80, 2, 40, 40, 4, 40]], s) for s in range(2)])
    assert large < 1.4 * small                                 # v1 rule: ~2.2x
