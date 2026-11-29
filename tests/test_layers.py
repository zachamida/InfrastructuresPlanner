import numpy as np
import pytest
from matplotlib.figure import Figure

from InfrastructuresPlanner.envs import (BridgeLayout, ElementLocation, HealthHistory, InfraParameters,
                                         InfraPlannerEnv, RecordBridgeHealth, animate_bridge_layers,
                                         plot_bridge_health, plot_bridge_layers, plot_network_health)
from InfrastructuresPlanner.envs.bridge_layers import BridgeLayerView
from InfrastructuresPlanner.envs.parameters import CATEGORY_NAMES, DEFAULT_LAYER_ORDER

MANUAL = {
    "Beams": [("BM-G1", 0, 1, 0), ("BM-G2", 0, 1, 1)],
    (0, "Front Wall"): [("FW-N", 0.0, 0.1), ("FW-S", 0.9, 1.0)],
    (1, "Slabs"): ["SL-A", "SL-B"],
    "Guardrail": [{"id": "GR-L", "lane": 0}, {"id": "GR-R", "lane": 1}],
}


def run_episode(env, seed=0, years=None):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    done = False
    while not done:
        *_, done, _ = env.step(env.action_space.sample())
    return env


@pytest.fixture(scope="module")
def bridge_run():
    return run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, total_years=20)))


# ----------------------------------------------------------------------------- layout

def test_automatic_layout():
    layout = InfraPlannerEnv().layout
    assert [CATEGORY_NAMES[c] for c in layout.layer_order] == list(DEFAULT_LAYER_ORDER)
    network = InfraParameters().network
    for b in range(network.shape[0]):
        ids = [layout.id(b, c, e) for c in range(6) for e in range(network[b, c])]
        assert len(set(ids)) == len(ids)
        for c in range(6):
            locations = [layout.location(b, c, e) for e in range(network[b, c])]
            np.testing.assert_allclose([l.start for l in locations], np.arange(network[b, c]) / network[b, c])
            assert locations[-1].end == 1.0 and all(l.lane == 0 for l in locations)
    assert layout.id(0, CATEGORY_NAMES.index("Slabs"), 1) == "SL-02"
    assert layout.find("WW-04") == (CATEGORY_NAMES.index("Wing Wall"), 3)


def test_manual_layout():
    params = InfraParameters(network=[[2, 2, 3, 2, 4, 3], [2, 2, 2, 2, 2, 2]], element_layout=MANUAL)
    layout = InfraPlannerEnv(params=params).layout
    beams, front, slabs, guard = (CATEGORY_NAMES.index(n) for n in ("Beams", "Front Wall", "Slabs", "Guardrail"))
    assert layout.location(1, beams, 1) == ElementLocation("BM-G2", 0.0, 1.0, 1)        # every bridge
    assert layout.location(0, front, 1) == ElementLocation("FW-S", 0.9, 1.0, 0)          # one bridge
    assert layout.id(1, front, 0) == "FW-01"                                            # others automatic
    assert layout.location(1, slabs, 1) == ElementLocation("SL-B", 0.5, 1.0, 0)          # ID only
    assert layout.n_lanes(0, guard) == 2 and layout.find("GR-R", bridge=1) == (guard, 1)


@pytest.mark.parametrize("layout, message", [
    ({"Beams": ["BM-A"]}, "gives 1 locations"),
    ({"Arch": ["A", "B"]}, "Unknown structural category"),
    ({"Beams": [("BM-A", 0, 0.6), ("BM-B", 0.5, 1)]}, "overlap"),
    ({"Beams": [("BM-A", 0, 0.5), ("BM-A", 0.5, 1)]}, "Duplicate element ID"),
    ({"Beams": [("BM-A", 0.6, 0.4), ("BM-B", 0.5, 1)]}, "start < end"),
    ({(5, "Beams"): ["A", "B"]}, "bridge 5"),
])
def test_invalid_manual_layout(layout, message):
    with pytest.raises(ValueError, match=message):
        InfraParameters(element_layout=layout)


def test_invalid_layer_order():
    with pytest.raises(ValueError, match="layer_order"):
        InfraParameters(layer_order=("Beams", "Slabs"))


def test_layout_does_not_change_the_simulation():
    custom = InfraParameters(element_layout=MANUAL, layer_order=tuple(reversed(DEFAULT_LAYER_ORDER)))
    observations = []
    for params in (None, custom):
        env = InfraPlannerEnv(infra_lvl=3, params=params, total_years=8)
        obs, _ = env.reset(seed=2)
        env.action_space.seed(2)
        trajectory = [obs]
        for _ in range(7):
            trajectory.append(env.step(env.action_space.sample())[0])
        observations.append(np.array(trajectory))
    np.testing.assert_array_equal(*observations)


# ----------------------------------------------------------------------------- history and existing plots

def test_history_keeps_the_layout(tmp_path):
    params = InfraParameters(network=[[2, 2, 3, 2, 4, 3], [2, 2, 2, 2, 2, 2]], element_layout=MANUAL)
    env = run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, params=params, total_years=5)))
    env.history.save(tmp_path / "h.npz")
    loaded = HealthHistory.load(tmp_path / "h.npz")
    assert loaded.layout.id(0, CATEGORY_NAMES.index("Front Wall"), 1) == "FW-S"
    table = loaded.to_columns()
    assert "FW-S" in set(table["element_id"])
    old_meta = {k: v for k, v in env.history.meta.items() if k != "layout"}     # saved before layouts existed
    assert HealthHistory(old_meta).layout.id(0, CATEGORY_NAMES.index("Front Wall"), 1) == "FW-02"


def test_plots_use_element_ids(bridge_run):
    history = bridge_run.history
    fig = plot_bridge_health(history, 0, max_elements=None)
    labels = {t.get_text() for ax in fig.axes for t in ax.texts}
    assert {"SL-01", "SL-02", "SL-03", "PV-01", "WW-04"} <= labels
    panels = [ax.get_title(loc="left").split(" · ")[0] for ax in fig.axes[2:]]
    assert panels == list(DEFAULT_LAYER_ORDER)                                  # panels in layer order
    rows = [t.get_text() for t in plot_network_health(history, max_elements=None).axes[0].get_yticklabels()]
    assert "B1 · Slabs · SL-02" in rows


# ----------------------------------------------------------------------------- layered heatmap

def test_plot_bridge_layers(bridge_run):
    history = bridge_run.history
    fig = plot_bridge_layers(history, 0, year=10)
    assert isinstance(fig, Figure)
    view = BridgeLayerView(history, 0)
    view.update(10)
    values = view.cells.get_array()
    assert len(values) == history.network[0].sum()
    condition = history.condition_at(10, 0)
    for value, (c, e) in zip(values, view.index):
        np.testing.assert_allclose(value, condition[c, e])
    with pytest.raises(ValueError, match="not recorded"):
        plot_bridge_layers(history, 0, year=0)


def test_layer_view_geometry_and_unsimulated_cells():
    params = InfraParameters(network=[[2, 2, 3, 2, 4, 3]], element_layout={"Front Wall": [("FW-N", 0, 0.1),
                                                                                          ("FW-S", 0.9, 1)]})
    env = run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=1, params=params, total_years=6)))
    view = BridgeLayerView(env.history, 0)
    view.update(int(env.history.years[-1]))
    front = CATEGORY_NAMES.index("Front Wall")
    cell = view.cells.get_paths()[view.index.index((front, 1))]
    assert cell.vertices[:, 0].min() == pytest.approx(0.902, abs=1e-3)          # FW-S drawn at the end
    values = np.asarray(view.cells.get_array())
    simulated = [env.history.simulated[0][c, e] for c, e in view.index]
    assert np.all(np.isnan(values[~np.array(simulated)]))                        # only Beams simulated
    assert np.all(np.isfinite(values[np.array(simulated)]))


def test_animation_and_saving(bridge_run, tmp_path):
    anim = animate_bridge_layers(bridge_run.history, 0)
    assert len(list(anim.new_frame_seq())) == len(bridge_run.history.years)
    assert "<img" in anim.to_jshtml(fps=10)                                     # renders every frame
    animate_bridge_layers(bridge_run.history, 0, save_path=tmp_path / "b.gif", fps=10, dpi=50)
    animate_bridge_layers(bridge_run.history, 0, save_path=tmp_path / "b.html", fps=10, dpi=50)
    assert (tmp_path / "b.gif").stat().st_size > 0 and (tmp_path / "b.html").stat().st_size > 0
    with pytest.raises(ValueError):
        animate_bridge_layers(bridge_run.history, 0, save_path=tmp_path / "b.txt")


def test_wrapper_layers_live_and_saved_animations(tmp_path):
    with pytest.warns(UserWarning, match="live view"):                          # headless test backend
        env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, total_years=5), live=True,
                                 save_dir=str(tmp_path), save_animations=True)
    run_episode(env)
    assert env.history.recorded.sum() == 5
    assert isinstance(env.plot_layers(0), Figure)
    assert (tmp_path / "bridge-health-episode-0-bridge-1-layers.gif").exists()


# ----------------------------------------------------------------------------- bridges with hundreds of elements

@pytest.fixture(scope="module")
def large_run():
    guardrail = [(f"GR-{side}{k + 1:03d}", k / 100, (k + 1) / 100, lane) for lane, side in enumerate("LR")
                 for k in range(100)]                                         # left and right, 100 segments each
    params = InfraParameters(network=[[400, 2, 100, 200, 4, 100]], element_layout={"Guardrail": guardrail})
    return run_episode(RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2, total_years=4, params=params)))


def test_dense_layers_group_elements(large_run):
    history = large_run.history
    view = BridgeLayerView(history, 0)
    view.update(4)
    beams, guardrail = CATEGORY_NAMES.index("Beams"), CATEGORY_NAMES.index("Guardrail")
    members = sorted((c, e) for c, group in view.members for e in group)        # each element in one cell
    assert members == sorted((c, e) for c in range(6) for e in range(history.network[0, c]))
    assert sum(c == beams for c, _ in view.members) <= view.max_cells
    assert sum(c == guardrail for c, _ in view.members) <= 2 * view.max_cells   # two lanes
    assert all(bounds[2] > 0 for bounds in view.cell_bounds)
    sizes = [len(group) for c, group in view.members if c == beams]
    assert max(sizes) > 1 and max(sizes) - min(sizes) <= 1                      # balanced groups
    condition = history.condition_at(4, 0)
    for value, (c, group) in zip(view.cells.get_array(), view.members):         # each cell: its worst element
        assert value == pytest.approx(min(condition[c, e] for e in group))
    assert f"Beams {min(sizes)}-{max(sizes)}" in view.ax.get_title(loc="left")


def test_worst_element_is_outlined_and_named(large_run):
    history = large_run.history
    view = BridgeLayerView(history, 0)
    view.update(4)
    condition = history.condition_at(4, 0)
    slabs = CATEGORY_NAMES.index("Slabs")
    worst = int(np.argmin(condition[slabs, :100]))
    marker = view.worst[slabs]
    assert marker.text.get_text() == f"worst {history.layout.id(0, slabs, worst)} · {condition[slabs, worst]:.0f}"
    cell = next(i for i, (c, group) in enumerate(view.members) if c == slabs and worst in group)
    np.testing.assert_allclose(marker.outline.get_bbox().bounds, view.cell_bounds[cell])
    assert CATEGORY_NAMES.index("Front Wall") not in view.worst                # every front wall is labelled
    labels = [t.get_text() for t in view.ax.get_yticklabels()]
    assert "Slabs (100)" in labels and "Front Wall" in labels


def test_layer_view_options(large_run, bridge_run):
    history = large_run.history
    every = BridgeLayerView(history, 0, max_cells=None, timeline=False)
    assert len(every.members) == history.network[0].sum() and all(b[2] > 0 for b in every.cell_bounds)
    assert BridgeLayerView(bridge_run.history, 0).worst == {}                   # small bridge: all labelled
    assert len(BridgeLayerView(bridge_run.history, 0, mark_worst=True).worst) == 6
    assert BridgeLayerView(history, 0, mark_worst=False).worst == {}
    with pytest.raises(ValueError):
        BridgeLayerView(history, 0, max_cells=0)
    with pytest.raises(ValueError):
        BridgeLayerView(history, 0, mark_worst="yes")


def test_large_bridge_animation(large_run, tmp_path):
    animate_bridge_layers(large_run.history, 0, save_path=tmp_path / "large.gif", fps=10, dpi=40)
    assert (tmp_path / "large.gif").stat().st_size > 0
