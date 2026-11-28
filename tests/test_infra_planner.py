import numpy as np
import pytest
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

import InfrastructuresPlanner
from InfrastructuresPlanner.envs import CATEGORY_NAMES, InfraPlannerEnv
from InfrastructuresPlanner.envs import decision_makers
from InfrastructuresPlanner.envs.utils import SpaceTransformation, StateConstraints

LEVELS = [0, 1, 2]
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
]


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
    assert InfrastructuresPlanner.__version__ == "2.0.0"


@pytest.mark.parametrize("env_id,level", [("InfraPlanner-v2", 0), ("InfraPlanner-Element-v2", 0),
                                          ("InfraPlanner-Category-v2", 1), ("InfraPlanner-Bridge-v2", 2)])
def test_registered_ids(env_id, level):
    env = gym.make(env_id)
    assert env.unwrapped.infra_lvl == level
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.step(env.action_space.sample())
    env.close()


@pytest.mark.parametrize("kwargs", CONFIGS, ids=lambda k: ",".join(f"{a}={b}" for a, b in k.items()))
def test_check_env(kwargs):
    check_env(InfraPlannerEnv(**kwargs), skip_render_check=True)


def test_works_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = InfraPlannerEnv()
    env.reset(seed=0)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        InfraPlannerEnv(infra_lvl=3)
    with pytest.raises(ValueError):
        InfraPlannerEnv(infra_lvl=1, extended_obs=True)
    with pytest.raises(ValueError):
        InfraPlannerEnv(render_mode="ascii")


# ----------------------------------------------------------------------------- spaces

def test_action_spaces():
    assert InfraPlannerEnv(infra_lvl=0).action_space == spaces.Discrete(5)
    for lvl in (1, 2):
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


@pytest.mark.parametrize("kwargs", CONFIGS, ids=lambda k: ",".join(f"{a}={b}" for a, b in k.items()))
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


# ----------------------------------------------------------------------------- experts, agents, rendering

@pytest.mark.parametrize("kwargs", [dict(infra_lvl=0), dict(infra_lvl=1), dict(infra_lvl=2),
                                    dict(infra_lvl=2, discrete_actions=True)])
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
