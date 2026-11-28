import numpy as np
import pytest
import gymnasium as gym
from matplotlib.figure import Figure

import InfrastructuresPlanner  # noqa: F401  (registers the environments)
from InfrastructuresPlanner.envs import (HealthHistory, InfraParameters, InfraPlannerEnv, RecordBridgeHealth,
                                         plot_bridge_health, plot_network_health)


def run_episode(env, seed=0, total=None):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    done, steps = False, 0
    while not done and (total is None or steps < total):
        *_, done, _ = env.step(env.action_space.sample())
        steps += 1
    return env


@pytest.fixture(scope="module")
def bridge_run():
    return run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, total_years=30)))


@pytest.fixture(scope="module")
def network_run():
    return run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=3, total_years=25)))


# ----------------------------------------------------------------------------- recording

def test_history_matches_environment_state(bridge_run):
    env, history = bridge_run.unwrapped, bridge_run.history
    year = env.current_year
    assert history.years[0] == 1 and history.years[-1] == year == 30
    det = env.deterioration
    mask = history.element_mask
    np.testing.assert_allclose(history.condition("true")[year][mask],
                               det.ST.transformed_to_original(det.cs[..., 0])[mask], rtol=1e-5)
    np.testing.assert_allclose(history.condition("estimate")[year][mask],
                               det.ST.transformed_to_original(det.e_Ex[..., 0])[mask], rtol=1e-5)
    assert np.all(np.isnan(history.condition("true")[year][~mask]))     # unused element slots


def test_recorded_actions_match_intervention_counts(bridge_run):
    env, history = bridge_run.unwrapped, bridge_run.history
    counts = env.interventions.counts
    for a in range(5):
        np.testing.assert_array_equal((history.action == a).sum(axis=0), counts[..., a])


def test_simulated_elements_per_level():
    network = InfraParameters().network
    expected = {0: 1, 1: network[0, 0], 2: network[0].sum(), 3: network.sum()}
    for level, n in expected.items():
        env = run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=level, total_years=6)))
        assert env.history.simulated.sum() == n
        assert env.history.simulated_bridges() == ([0, 1] if level == 3 else [0])


def test_inspections_recorded_on_schedule(bridge_run):
    env, history = bridge_run.unwrapped, bridge_run.history
    freq = env.inspections.inspection_frq[0]
    inspected_years = [y for y in history.years if np.isfinite(history.inspection[y, 0]).any()]
    # an inspection made in the step of year t measures the state of year t + 1
    assert inspected_years == [y for y in history.years if y - 1 == 1 or (y - 1 != 0 and (y - 1) % freq == 0)]
    # every simulated element is inspected in an inspection year, nothing else is
    y = inspected_years[0]
    np.testing.assert_array_equal(np.isfinite(history.inspection[y]), history.simulated)


def test_recording_toggle_and_episode_trigger():
    env = RecordBridgeHealth(InfraPlannerEnv(total_years=5), enabled=False)
    run_episode(env)
    assert env.history is None
    env.enabled = True
    run_episode(env)
    assert env.history is not None and env.history.recorded.sum() == 5

    env = RecordBridgeHealth(InfraPlannerEnv(total_years=5), episode_trigger=lambda ep: ep % 2 == 1)
    run_episode(env)
    assert env.history is None                      # episode 0 skipped
    run_episode(env, seed=1)
    first = env.history
    run_episode(env, seed=2)
    assert env.history is first                     # episode 2 skipped, latest recorded kept


def test_recording_does_not_change_the_simulation():
    plain = InfraPlannerEnv(infra_lvl=3, total_years=10)
    wrapped = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=3, total_years=10))
    for env in (plain, wrapped):
        env.reset(seed=4)
        env.action_space.seed(4)
    for _ in range(9):
        a = plain.action_space.sample()
        wrapped.action_space.sample()
        o1, r1, *_ = plain.step(a)
        o2, r2, *_ = wrapped.step(a)
        np.testing.assert_array_equal(o1, o2)
        assert r1 == r2


def test_works_with_gymnasium_make():
    env = run_episode(RecordBridgeHealth(gym.make("InfraPlanner-Network-v2", total_years=5)))
    assert env.history.simulated_bridges() == [0, 1]


def test_wrapper_requires_infraplanner():
    with pytest.raises(TypeError):
        RecordBridgeHealth(gym.make("CartPole-v1"))


def test_plot_before_recording_raises():
    with pytest.raises(RuntimeError):
        RecordBridgeHealth(InfraPlannerEnv()).plot()


# ----------------------------------------------------------------------------- data access

def test_save_and_load_roundtrip(bridge_run, tmp_path):
    history = bridge_run.history
    history.save(tmp_path / "history.npz")
    loaded = HealthHistory.load(tmp_path / "history.npz")
    assert loaded.meta == history.meta
    for name in HealthHistory.ARRAYS:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(history, name))
    np.testing.assert_allclose(loaded.condition(), history.condition(), equal_nan=True)


def test_table_view(bridge_run):
    history = bridge_run.history
    table = history.to_columns()
    n_rows = len(history.years) * history.simulated.sum()
    assert all(len(column) == n_rows for column in table.values())
    assert set(table["category"]) == {"Beams", "Front Wall", "Slabs", "Guardrail", "Wing Wall", "Pavement"}
    assert np.all(table["condition_lower"] <= table["condition"])
    assert np.all(table["condition"] <= table["condition_upper"])


def test_category_and_bridge_means(bridge_run):
    history = bridge_run.history
    cat = history.category_mean(0)
    det = bridge_run.unwrapped.deterioration
    year = history.years[-1]
    np.testing.assert_allclose(cat[year], det.ST.transformed_to_original(det.c_Ex[0, :, 0]), rtol=1e-5)


# ----------------------------------------------------------------------------- plots

@pytest.mark.parametrize("quantity", ["condition", "speed"])
def test_plot_bridge_health(network_run, quantity):
    for b in (0, 1):
        fig = plot_bridge_health(network_run.history, b, quantity=quantity)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2 + 6          # bridge, interventions, one panel per category


def test_plot_options_and_existing_figure(bridge_run):
    fig = Figure()
    out = bridge_run.plot(0, show_true=False, show_uncertainty=False, show_inspections=False,
                          show_interventions=False, fig=fig)
    assert out is fig


def test_plot_unsimulated_bridge_raises(bridge_run):
    with pytest.raises(ValueError, match="not simulated"):
        bridge_run.plot(1)


@pytest.mark.parametrize("level", [0, 1])
def test_plot_single_structure_levels(level):
    env = run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=level, total_years=8)))
    assert len(env.plot().axes) == 3


def test_plot_deterministic_model():
    env = run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, deterministic_model=True, total_years=8)))
    assert not env.history.has_estimates
    env.plot()
    plot_network_health(env.history)


def test_plot_network_health(network_run):
    fig = plot_network_health(network_run.history)
    assert isinstance(fig, Figure)


def test_save_figures_at_episode_end(tmp_path):
    env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=3, total_years=6), save_dir=str(tmp_path),
                             name_prefix="run")
    run_episode(env)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["run-episode-0-bridge-1.png", "run-episode-0-bridge-2.png", "run-episode-0-network.png"]
    assert env.saved_files == [str(tmp_path / n) for n in ["run-episode-0-bridge-1.png",
                                                           "run-episode-0-bridge-2.png",
                                                           "run-episode-0-network.png"]]
