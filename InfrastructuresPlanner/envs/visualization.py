"""Visualization module: health of the structural elements of each bridge over an episode.

Recording is opt-in and cheap (one copy of the state arrays per year); drawing is the expensive part and
only happens on request. To turn the visualization on, wrap the environment; to turn it off, don't:

    from InfrastructuresPlanner.envs import InfraPlannerEnv, RecordBridgeHealth

    env = RecordBridgeHealth(InfraPlannerEnv(infra_lvl=2))
    obs, info = env.reset(seed=0)
    ...                                    # run the episode
    fig = env.plot(bridge=0)               # per-bridge dashboard (matplotlib Figure)
    fig.savefig("bridge-1.png", dpi=150)

During training, record and save only some episodes:

    env = RecordBridgeHealth(env, save_dir="figures", episode_trigger=lambda ep: ep % 100 == 0)

A recorded episode is a :class:`HealthHistory`, which can be saved (``.npz``), reloaded and plotted later
with :func:`plot_bridge_health` and :func:`plot_network_health`.

Only the structures simulated at the chosen analysis level are shown: one element at the element level,
one structural category at the category level, one bridge at the bridge level and every bridge at the
network level. Large networks are trimmed to the worst structures: by default the 10 worst bridges and,
within a bridge, its 10 worst elements (ranked by their mean condition over the recorded years).
"""
import json
import math
import os
import warnings

import gymnasium as gym
import numpy as np

from InfrastructuresPlanner.envs.infra_planner import InfraPlannerEnv
from InfrastructuresPlanner.envs.layout import BridgeLayout
from InfrastructuresPlanner.envs.parameters import ACTION_NAMES, CATEGORY_NAMES
from InfrastructuresPlanner.envs.utils import SpaceTransformation

# Colours: categorical slots in fixed order (one per element of a structural category), text inks and
# chart chrome. The categorical palette is validated for colour-vision deficiency (adjacent pairs).
ELEMENT_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"             # primary text, bridge line, replacements
INK_SECONDARY = "#666666"   # axis text, legend keys, too many elements to tell apart
CONTEXT = "#c2c2c2"         # de-emphasised context lines (structural categories)
GRID = "#e7e7e7"
CRITICAL = "#dc3c3d"        # thresholds (status colour, always labelled)
MAINTENANCE = "#9c9c9c"
HEALTH_COLORS = ("#ec4647", "#efefef", "#257de0")   # diverging: deteriorated <-> functional <-> healthy
# intervention glyphs: maintenance triangles grow with the intensity, a replacement is a star
ACTION_MARKERS = {1: ("^", 5.0), 2: ("^", 6.5), 3: ("^", 8.0), 4: ("*", 10.5)}   # (marker, size in points)
# ranking of the structures, from the worst: condition summarised over the recorded years
RANKINGS = {"mean": "lowest mean condition", "final": "lowest final condition", "min": "lowest minimum condition"}


class HealthHistory:
    """Yearly snapshots of every structural element of the network during one episode.

    Arrays are indexed ``[year, bridge, category, element]`` and hold values on the transformed scale of the
    deterioration model; the ``condition`` / ``speed`` methods return the original scale. Years that were
    not recorded and unused element slots are NaN. ``action`` is the intervention applied to the element
    in the step that led to that year (0 do nothing ... 4 replace) and -1 if the element was not simulated.
    """

    ARRAYS = ("est_mean", "est_var", "true_state", "inspection", "inspection_var", "action", "reward", "recorded")

    def __init__(self, meta, arrays=None):
        self.meta = meta
        self.network = np.asarray(meta["network"], dtype=int)
        self.ST = SpaceTransformation(meta["n_transform"], meta["max_condition"], meta["min_condition"])
        n_years = meta["total_years"] + 1
        shape = (n_years,) + self.network.shape + (int(self.network.max()),)
        self.element_mask = np.arange(shape[-1]) < self.network[..., None]          # (bridge, category, element)
        self.layout = BridgeLayout.from_meta(meta.get("layout"), self.network)       # element IDs and locations
        if arrays is None:
            arrays = dict(est_mean=np.full(shape + (2,), np.nan, np.float32),        # [condition, speed]
                          est_var=np.full(shape + (2,), np.nan, np.float32),
                          true_state=np.full(shape + (2,), np.nan, np.float32),
                          inspection=np.full(shape, np.nan, np.float32),
                          inspection_var=np.full(shape, np.nan, np.float32),
                          action=np.full(shape, -1, np.int8),
                          reward=np.full(n_years, np.nan),
                          recorded=np.zeros(n_years, bool))
        for name in self.ARRAYS:
            setattr(self, name, arrays[name])

    @classmethod
    def from_env(cls, env):
        env = env.unwrapped
        p = env.params
        meta = dict(network=p.network.tolist(), total_years=env.total_years, level=env.level,
                    deterministic=env.deterministic_model, category_names=list(CATEGORY_NAMES),
                    critical_state=[[float(v) for v in cs] for cs in p.critical_state],
                    shutdown_cond=float(p.shutdown_cond), shutdown_speed=float(p.shutdown_speed),
                    functional_cond=float(p.functional_cond), n_transform=int(p.n_transform),
                    max_condition=float(p.max_condition), min_condition=float(p.min_condition),
                    layout=env.layout.to_meta())
        return cls(meta)

    # ------------------------------------------------------------------ recording
    def record(self, env, prev_counts, reward=np.nan):
        """Snapshot of ``env`` at its current year. ``prev_counts`` are the intervention counts before the
        step (they identify the elements simulated during the step and the action each one received)."""
        env = env.unwrapped
        year = env.current_year
        det, inspections = env.deterioration, env.inspections
        outside = ~self.element_mask
        self.true_state[year] = det.cs[..., 0:2]
        self.true_state[year][outside] = np.nan
        if not env.deterministic_model:
            self.est_mean[year] = det.e_Ex[..., 0:2]
            self.est_var[year] = det.e_Var[..., [0, 1], [0, 1]]
            self.est_mean[year][outside] = np.nan
        # inspections made during the step measure the state of this year
        new = inspections.last_year == year - 1
        self.inspection[year] = np.where(new, inspections.last_value, np.nan)
        self.inspection_var[year] = np.where(new, inspections.last_var, np.nan)
        delta = env.interventions.counts - prev_counts
        maintained = delta[..., 1:].sum(axis=-1) > 0
        action = np.where(maintained, delta[..., 1:].argmax(axis=-1) + 1, 0)
        self.action[year] = np.where(delta.sum(axis=-1) > 0, action, -1)
        self.reward[year] = reward
        self.recorded[year] = True

    # ------------------------------------------------------------------ queries (original scale)
    @property
    def years(self):
        return np.flatnonzero(self.recorded)

    @property
    def has_estimates(self):
        return not self.meta["deterministic"]

    @property
    def simulated(self):
        """(bridge, category, element) mask of the elements simulated during the episode."""
        return (self.action >= 0).any(axis=0)

    def simulated_bridges(self):
        return [int(b) for b in np.flatnonzero(self.simulated.any(axis=(1, 2)))]

    def condition(self, kind="estimate"):
        """Condition on the original scale, ``kind`` in {'estimate', 'lower', 'upper', 'true'} (lower and
        upper bound the estimate's 95% interval)."""
        if kind == "true":
            return self.ST.transformed_to_original(self.true_state[..., 0])
        mu = self.est_mean[..., 0].astype(float)
        if kind == "estimate":
            return self.ST.transformed_to_original(mu)
        sign = {"lower": -1, "upper": 1}[kind]
        return self.ST.transformed_to_original(mu + sign * 2 * np.sqrt(self.est_var[..., 0]))

    def speed(self, kind="estimate"):
        """Deterioration speed on the original scale (condition points per year), ``kind`` as in
        :meth:`condition`."""
        if kind == "true":
            return self.ST.transformed_to_original_speed(self.true_state[..., 0], self.true_state[..., 1], 0.0)[0]
        mean, _, _, upper, lower = self.ST.transformed_to_original_speed(
            self.est_mean[..., 0], self.est_mean[..., 1], self.est_var[..., 1])
        return {"estimate": mean, "lower": lower, "upper": upper}[kind]

    def condition_at(self, year, bridge, kind="estimate"):
        """(category, element) condition of ``bridge`` in ``year`` on the original scale."""
        if kind == "true" or not self.has_estimates:
            return self.ST.transformed_to_original(self.true_state[year, bridge, ..., 0])
        return self.ST.transformed_to_original(self.est_mean[year, bridge, ..., 0])

    def inspection_condition(self):
        """Inspected condition on the original scale (NaN where there was no inspection)."""
        return self.ST.transformed_to_original(self.inspection)

    def category_mean(self, bridge, quantity="condition", kind="estimate"):
        """(year, category) state of the structural categories of ``bridge`` (mean of the simulated
        elements on the transformed scale, as aggregated by the environment), on the original scale."""
        src = self.true_state if kind == "true" else self.est_mean
        mask = self.simulated[bridge][None, :, :, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # categories without simulated elements
            mean_tr = np.nanmean(np.where(mask, src[:, bridge], np.nan), axis=2)
        return self._to_original(mean_tr, quantity)

    def bridge_mean(self, bridge, quantity="condition", kind="estimate"):
        """Yearly state of ``bridge`` (mean of its simulated structural categories), on the original scale."""
        src = self.true_state if kind == "true" else self.est_mean
        mask = self.simulated[bridge][None, :, :, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cat_tr = np.nanmean(np.where(mask, src[:, bridge], np.nan), axis=2)
            mean_tr = np.nanmean(cat_tr, axis=1)
        return self._to_original(mean_tr, quantity)

    # ------------------------------------------------------------------ ranking (worst first)
    def _scores(self, series, rank_by):
        """Summary of ``series`` [year, ...] over the recorded years; lower means worse."""
        values = series[self.years]
        if rank_by == "mean":
            return np.nanmean(values, axis=0)
        if rank_by == "final":
            return values[-1]
        return np.nanmin(values, axis=0)

    @staticmethod
    def _check_ranking(n, rank_by):
        if rank_by not in RANKINGS:
            raise ValueError(f"rank_by must be one of {list(RANKINGS)}, got {rank_by!r}")
        if n is not None and n < 1:
            raise ValueError("the number of structures to show must be at least 1 (or None for all)")

    def worst_bridges(self, n=10, rank_by="mean"):
        """Simulated bridges from the worst to the best condition (at most ``n``; all if ``n`` is None).
        ``rank_by``: 'mean', 'final' or 'min' condition over the recorded years."""
        self._check_ranking(n, rank_by)
        kind = "estimate" if self.has_estimates else "true"
        bridges = self.simulated_bridges()
        scores = [float(self._scores(self.bridge_mean(b, "condition", kind), rank_by)) for b in bridges]
        order = [bridges[i] for i in np.argsort(scores, kind="stable")]
        return order if n is None else order[:n]

    def worst_elements(self, bridge, n=10, rank_by="mean"):
        """(category, element) pairs of the simulated elements of ``bridge``, from the worst to the best
        condition (at most ``n``; all if ``n`` is None)."""
        self._check_ranking(n, rank_by)
        kind = "estimate" if self.has_estimates else "true"
        pairs = [(int(c), int(e)) for c, e in np.argwhere(self.simulated[bridge])]
        condition = self.condition(kind)[:, bridge]
        scores = [float(self._scores(condition[:, c, e], rank_by)) for c, e in pairs]
        order = [pairs[i] for i in np.argsort(scores, kind="stable")]
        return order if n is None else order[:n]

    def _to_original(self, state_tr, quantity):
        if quantity == "condition":
            return self.ST.transformed_to_original(state_tr[..., 0])
        return self.ST.transformed_to_original_speed(state_tr[..., 0], state_tr[..., 1], 0.0)[0]

    def interventions_per_year(self, bridge):
        """(year, 2) number of maintenance actions and replacements applied in ``bridge``."""
        action = self.action[:, bridge]
        return np.stack([((action >= 1) & (action <= 3)).sum(axis=(1, 2)), (action == 4).sum(axis=(1, 2))], axis=1)

    def to_columns(self):
        """Table view: one row per (year, bridge, category, element) simulated, as a dict of 1-D arrays."""
        years = self.years
        idx = np.argwhere(self.simulated)
        t = np.repeat(years, len(idx))
        b, c, e = (np.tile(idx[:, k], len(years)) for k in range(3))
        cond, lower, upper, true = (self.condition(k)[t, b, c, e] for k in ("estimate", "lower", "upper", "true"))
        ids = np.array([self.layout.id(bb, cc, ee) for bb, cc, ee in zip(b, c, e)], dtype=object)
        return dict(year=t, bridge=b, category=np.array(self.meta["category_names"])[c], element=e, element_id=ids,
                    condition=cond, condition_lower=lower, condition_upper=upper, true_condition=true,
                    speed=self.speed()[t, b, c, e], inspection=self.inspection_condition()[t, b, c, e],
                    action=self.action[t, b, c, e])

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        np.savez_compressed(path, meta=json.dumps(self.meta), **{name: getattr(self, name) for name in self.ARRAYS})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(json.loads(str(data["meta"])), {name: data[name] for name in cls.ARRAYS})


class RecordBridgeHealth(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Record the health of every structural element during the episodes of an ``InfraPlannerEnv``.

    Args:
        env: an ``InfraPlannerEnv`` (possibly wrapped, e.g. by ``gymnasium.make``).
        save_dir: if given, the figures of every recorded episode are saved there when it ends.
        episode_trigger: ``f(episode_id) -> bool`` selecting the episodes to record (default: all).
        bridges: bridges whose figures are saved (default: the ``max_bridges`` worst simulated bridges).
        max_bridges: number of worst bridges shown in the saved figures / network overview (None: all).
        max_elements: number of worst elements shown per bridge (None: all).
        rank_by: ranking of the worst structures: 'mean', 'final' or 'min' condition over the episode.
        name_prefix: prefix of the saved files.
        overview: also save the network overview when more than one bridge is simulated.
        dpi: resolution of the saved figures.
        plot_kwargs: keyword arguments passed to :func:`plot_bridge_health` for the saved figures.
        save_animations: also save the layered heatmap of each saved bridge as a GIF (slower).
        live: open a window showing the layered heatmap while the episode runs (interactive backend only).
        live_bridge: bridge shown live (default: the first simulated bridge).
        live_every: refresh the live window every ``live_every`` years.
        enabled: switch the recording on/off (can be changed at any time).
    """

    def __init__(self, env, save_dir=None, episode_trigger=None, bridges=None, max_bridges=10, max_elements=10,
                 rank_by="mean", name_prefix="bridge-health", overview=True, dpi=150, plot_kwargs=None,
                 save_animations=False, live=False, live_bridge=None, live_every=1, enabled=True):
        gym.utils.RecordConstructorArgs.__init__(self, save_dir=save_dir, episode_trigger=episode_trigger,
                                                 bridges=bridges, max_bridges=max_bridges, max_elements=max_elements,
                                                 rank_by=rank_by, name_prefix=name_prefix, overview=overview,
                                                 dpi=dpi, plot_kwargs=plot_kwargs, save_animations=save_animations,
                                                 live=live, live_bridge=live_bridge, live_every=live_every,
                                                 enabled=enabled)
        gym.Wrapper.__init__(self, env)
        if not isinstance(env.unwrapped, InfraPlannerEnv):
            raise TypeError("RecordBridgeHealth wraps an InfraPlannerEnv")
        self.save_dir = save_dir
        self.episode_trigger = episode_trigger
        HealthHistory._check_ranking(max_bridges, rank_by)
        HealthHistory._check_ranking(max_elements, rank_by)
        self.bridges = bridges
        self.max_bridges = max_bridges
        self.max_elements = max_elements
        self.rank_by = rank_by
        self.name_prefix = name_prefix
        self.overview = overview
        self.dpi = dpi
        self.plot_kwargs = plot_kwargs or {}
        self.save_animations = save_animations
        self.enabled = enabled
        self._live = None
        if live:
            from InfrastructuresPlanner.envs.bridge_layers import LiveBridgeLayers
            self._live = LiveBridgeLayers(live_bridge, live_every)
        self.episode_id = -1
        self.history = None          # latest recorded episode
        self.saved_files = []        # files saved for the latest recorded episode
        self._recording = False
        self._prev_counts = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode_id += 1
        self._recording = self.enabled and (self.episode_trigger is None or bool(self.episode_trigger(self.episode_id)))
        if self._recording:
            base = self.env.unwrapped
            self.history = HealthHistory.from_env(base)
            self.history.record(base, np.zeros_like(base.interventions.counts))
            self._prev_counts = base.interventions.counts.copy()
            self.saved_files = []
            if self._live is not None:
                self._live.start(self.history, base.current_year)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._recording and self.enabled:
            base = self.env.unwrapped
            self.history.record(base, self._prev_counts, reward)
            np.copyto(self._prev_counts, base.interventions.counts)
            if self._live is not None:
                self._live.refresh(base.current_year, force=terminated or truncated)
            if (terminated or truncated) and self.save_dir is not None:
                self.save_figures()
        return obs, reward, terminated, truncated, info

    def _require_history(self):
        if self.history is None:
            raise RuntimeError("No episode has been recorded yet: call reset() (with the recording enabled).")
        return self.history

    def plot(self, bridge=0, **kwargs):
        """Dashboard of ``bridge`` for the latest recorded episode (see :func:`plot_bridge_health`)."""
        kwargs = {"max_elements": self.max_elements, "rank_by": self.rank_by, **kwargs}
        return plot_bridge_health(self._require_history(), bridge, **kwargs)

    def plot_network(self, **kwargs):
        """Overview of the worst bridges for the latest recorded episode (see :func:`plot_network_health`)."""
        kwargs = {"max_bridges": self.max_bridges, "max_elements": self.max_elements, "rank_by": self.rank_by,
                  **kwargs}
        return plot_network_health(self._require_history(), **kwargs)

    def plot_layers(self, bridge=0, year=None, **kwargs):
        """Layered health heatmap of ``bridge`` in ``year`` (see :func:`bridge_layers.plot_bridge_layers`)."""
        from InfrastructuresPlanner.envs.bridge_layers import plot_bridge_layers
        return plot_bridge_layers(self._require_history(), bridge, year, **kwargs)

    def animate_layers(self, bridge=0, save_path=None, **kwargs):
        """Animation of the layered health heatmap of ``bridge`` over the latest recorded episode (see
        :func:`bridge_layers.animate_bridge_layers`)."""
        from InfrastructuresPlanner.envs.bridge_layers import animate_bridge_layers
        return animate_bridge_layers(self._require_history(), bridge, save_path=save_path, **kwargs)

    def save_figures(self, directory=None):
        """Save the figures of the latest recorded episode; returns the file paths."""
        history = self._require_history()
        directory = directory or self.save_dir or "."
        os.makedirs(directory, exist_ok=True)
        stem = os.path.join(directory, f"{self.name_prefix}-episode-{self.episode_id}")
        bridges = self.bridges if self.bridges is not None else history.worst_bridges(self.max_bridges, self.rank_by)
        paths = []
        for b in bridges:
            fig = self.plot(b, **self.plot_kwargs)
            paths.append(f"{stem}-bridge-{b + 1}.png")
            fig.savefig(paths[-1], dpi=self.dpi)
            if self.save_animations:
                paths.append(f"{stem}-bridge-{b + 1}-layers.gif")
                self.animate_layers(b, save_path=paths[-1])
        if self.overview and len(history.simulated_bridges()) > 1:
            paths.append(f"{stem}-network.png")
            self.plot_network().savefig(paths[-1], dpi=self.dpi)
        self.saved_files = paths
        return paths


# ====================================================================== plots
def _new_figure(fig, figsize):
    from matplotlib.figure import Figure
    if fig is None:
        return Figure(figsize=figsize, layout="constrained")
    fig.clear()
    fig.set_layout_engine("constrained")
    return fig


def _style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(CONTEXT)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=3, width=0.6)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


def _threshold(ax, y, label, x_text):
    ax.axhline(y, color=CRITICAL, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(label, (x_text, y), xytext=(2, 2), textcoords="offset points", ha="left", va="bottom",
                fontsize=7, color=INK_SECONDARY)


def _value_range(arrays, extra=(), pad=0.06, clip=None):
    """(low, high) covering the finite values of ``arrays`` and the ``extra`` values, padded."""
    values = np.concatenate([np.ravel(a)[np.isfinite(np.ravel(a))] for a in arrays] + [np.asarray(extra, float)])
    low, high = float(values.min()), float(values.max())
    margin = pad * max(high - low, 1e-6)
    low, high = low - margin, high + margin
    if clip is not None:
        low, high = max(low, clip[0]), min(high, clip[1])
    return low, high


def _end_labels(ax, x, items, min_gap):
    """Direct labels at the end of the lines; overlapping labels are spread apart with leader lines."""
    items = sorted((y, label) for y, label in items if np.isfinite(y))
    placed = []
    for y, label in items:
        placed.append([y, y, label])
        if len(placed) > 1 and placed[-1][1] - placed[-2][1] < min_gap:
            placed[-1][1] = placed[-2][1] + min_gap
    low, high = ax.get_ylim()
    overflow = max((p[1] for p in placed), default=low) - high
    if overflow > 0:                       # shift the group down to stay inside the axes
        for p in placed:
            p[1] -= overflow
    for y, y_label, label in placed:
        ax.annotate(label, (x, y), xytext=(x + 0.012 * (ax.get_xlim()[1] - ax.get_xlim()[0]), y_label),
                    textcoords="data", va="center", ha="left", fontsize=7, color=INK_SECONDARY,
                    arrowprops=dict(arrowstyle="-", color=CONTEXT, linewidth=0.6, shrinkA=0, shrinkB=1)
                    if abs(y_label - y) > 1e-9 else None, annotation_clip=False)


def plot_bridge_health(history, bridge=0, quantity="condition", show_true=True, show_uncertainty=True,
                       show_inspections=True, show_interventions=True, max_elements=10, rank_by="mean", fig=None):
    """Dashboard of the health of the structural elements of ``bridge`` over the recorded years.

    Top: the bridge (mean of its structural categories) against its categories, with the shutdown
    threshold. Middle: interventions per year. Bottom: one panel per structural category with, for each
    element, the estimated condition and its 95% interval, the true condition, the inspections and the
    interventions (triangles: maintenance, larger = more intense; star: replacement). Only the
    ``max_elements`` worst elements of the bridge get a panel line; the top panel always covers the whole
    bridge.

    Args:
        history: a :class:`HealthHistory` (e.g. ``RecordBridgeHealth.history``).
        bridge: bridge index (0-based).
        quantity: 'condition' or 'speed' (deterioration speed).
        max_elements: number of worst elements shown (None: all).
        rank_by: ranking of the worst elements: 'mean', 'final' or 'min' condition over the recorded years.
        fig: an existing matplotlib Figure to draw into (cleared); a new one is created by default.
    Returns:
        the matplotlib Figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    if quantity not in ("condition", "speed"):
        raise ValueError("quantity must be 'condition' or 'speed'")
    years = history.years
    if years.size == 0:
        raise ValueError("The history is empty: nothing has been recorded yet.")
    if not 0 <= bridge < history.network.shape[0]:
        raise ValueError(f"bridge must be in [0, {history.network.shape[0] - 1}]")
    simulated = history.simulated[bridge]
    sim_categories = [c for c in range(simulated.shape[0]) if simulated[c].any()]
    if not sim_categories:
        raise ValueError(f"Bridge {bridge} is not simulated at the {history.meta['level']} level; "
                         f"simulated bridges: {history.simulated_bridges()}")
    selected = history.worst_elements(bridge, max_elements, rank_by)
    shown = np.zeros_like(simulated)
    for c, e in selected:
        shown[c, e] = True
    layout = history.layout
    categories = sorted((c for c in sim_categories if shown[c].any()), key=layout.layer_rank)  # top layer first
    meta, names = history.meta, history.meta["category_names"]
    has_est = history.has_estimates
    getter = history.condition if quantity == "condition" else history.speed
    main = getter("estimate" if has_est else "true")[:, bridge]
    true = getter("true")[:, bridge] if (show_true and has_est) else None
    lower = getter("lower")[:, bridge] if (show_uncertainty and has_est) else None
    upper = getter("upper")[:, bridge] if (show_uncertainty and has_est) else None
    inspected = history.inspection_condition()[:, bridge] if (show_inspections and quantity == "condition") else None
    action = history.action[:, bridge]

    ncols = min(3, len(categories))
    nrows = math.ceil(len(categories) / ncols)
    width = max(4.4 * ncols + 0.8, 9.5)
    fig = _new_figure(fig, (width, 3.9 + 2.55 * nrows))
    gs = fig.add_gridspec(2 + nrows, ncols, height_ratios=[2.3, 0.8] + [2.5] * nrows)
    ax_bridge = fig.add_subplot(gs[0, :])
    ax_int = fig.add_subplot(gs[1, :], sharex=ax_bridge)
    span = years[-1] - years[0]
    x_max = years[-1] + max(3.0, 0.07 * span)          # room for the direct labels
    ylabel = "Condition" if quantity == "condition" else "Speed (points / year)"
    in_panels = [np.where(shown[None], main[years], np.nan)]
    if true is not None:
        in_panels.append(np.where(shown[None], true[years], np.nan))
    if quantity == "condition":
        criticals = [float(history.ST.transformed_to_original(meta["critical_state"][c][0])) for c in categories]
        bounds = (meta["min_condition"] - 1, meta["max_condition"] + 1)
        y_range = _value_range(in_panels, criticals + [meta["max_condition"]], clip=bounds)
    else:
        y_range = _value_range(in_panels, [0.0], clip=(-np.inf, 0.3))

    # ---------------------------------------------------------------- bridge vs categories
    _style_axes(ax_bridge)
    kind = "estimate" if has_est else "true"
    cat = history.category_mean(bridge, quantity, kind)
    several = len(sim_categories) > 1
    if several:
        for c in sim_categories:
            ax_bridge.plot(years, cat[years, c], color=CONTEXT, linewidth=1.0, solid_capstyle="round")
    bridge_line = history.bridge_mean(bridge, quantity, kind)
    if true is not None:
        ax_bridge.plot(years, history.bridge_mean(bridge, quantity, "true")[years], color=INK, linewidth=1.0,
                       linestyle=(0, (1, 1.6)))
    ax_bridge.plot(years, bridge_line[years], color=INK, linewidth=2.0, solid_capstyle="round")
    threshold = meta["shutdown_cond"] if quantity == "condition" else meta["shutdown_speed"]
    bridge_extra = [threshold, meta["max_condition"]] if quantity == "condition" else [threshold, 0.0]
    ax_bridge.set_ylim(*_value_range([cat[years][:, sim_categories], bridge_line[years]], bridge_extra,
                                     clip=(-np.inf, meta["max_condition"] + 1) if quantity == "condition" else (-np.inf, 0.3)))
    ax_bridge.set_xlim(years[0] - 0.5, x_max)
    _threshold(ax_bridge, threshold, f"shutdown ({threshold:g})", years[0] - 0.5)
    ax_bridge.set_ylabel(ylabel, fontsize=8.5, color=INK_SECONDARY)
    title = ("Bridge and its structural categories" if several else
             f"Bridge (only {names[sim_categories[0]]} is simulated at the {meta['level']} level)")
    n_simulated = int(simulated.sum())
    if len(selected) < n_simulated:
        title += f"  ·  panels below: the {len(selected)} worst of {n_simulated} elements ({RANKINGS[rank_by]})"
    ax_bridge.set_title(title, loc="left", fontsize=9.5, color=INK)
    plt_setp_hidden(ax_bridge.get_xticklabels())

    # ---------------------------------------------------------------- interventions per year
    _style_axes(ax_int)
    counts = history.interventions_per_year(bridge)[years]
    if counts.sum() > 0:
        ax_int.bar(years, counts[:, 0], width=0.8, color=MAINTENANCE, edgecolor="white", linewidth=0.5,
                   label="maintenance")
        if counts[:, 1].sum() > 0:
            ax_int.bar(years, counts[:, 1], width=0.8, bottom=counts[:, 0], color=INK, edgecolor="white",
                       linewidth=0.5, label="replacement")
        ax_int.legend(loc="upper left", fontsize=7, frameon=False, ncols=2, handlelength=1.0,
                      labelcolor=INK_SECONDARY, borderaxespad=0.1)
        ax_int.set_ylim(0, counts.sum(axis=1).max() * 1.45)
    else:
        ax_int.set_ylim(0, 1)
        ax_int.text(0.5, 0.5, "no interventions", transform=ax_int.transAxes, ha="center", va="center",
                    fontsize=8, color=INK_SECONDARY)
    ax_int.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    ax_int.set_ylabel("Interventions", fontsize=8.5, color=INK_SECONDARY)
    plt_setp_hidden(ax_int.get_xticklabels())

    # ---------------------------------------------------------------- one panel per structural category
    first = None
    capacity = 2 * len(ELEMENT_COLORS)      # hue x line style (solid, dashed)
    for i, c in enumerate(categories):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(gs[2 + row, col], sharex=ax_bridge, sharey=first)
        first = first or ax
        _style_axes(ax)
        elements = sorted((e for e in range(history.network[bridge, c]) if shown[c, e]),
                          key=lambda e: layout.sort_key(bridge, c, e))       # along the bridge
        many = len(elements) > capacity      # too many to tell apart: neutral lines without labels
        labels = []
        for k, e in enumerate(elements):
            color = INK_SECONDARY if many else ELEMENT_COLORS[k % len(ELEMENT_COLORS)]
            style = "-" if (many or k < len(ELEMENT_COLORS)) else (0, (5, 2))
            y = main[years, c, e]
            if lower is not None:
                ax.fill_between(years, lower[years, c, e], upper[years, c, e], color=color, alpha=0.12, linewidth=0)
            if true is not None:
                ax.plot(years, true[years, c, e], color=color, linewidth=1.0, linestyle=(0, (1, 1.6)))
            ax.plot(years, y, color=color, linewidth=1.5, linestyle=style, solid_capstyle="round", zorder=3)
            if inspected is not None:
                ax.plot(years, inspected[years, c, e], linestyle="", marker="o", markersize=4.2, color=color,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=4)
            if show_interventions:
                for a, (marker, size) in ACTION_MARKERS.items():
                    hit = action[years, c, e] == a
                    if hit.any():
                        ax.plot(years[hit], y[hit], linestyle="", marker=marker, markersize=size, color=color,
                                markeredgecolor="white", markeredgewidth=0.7, zorder=5)
            labels.append((y[-1], layout.id(bridge, c, e)))
        if quantity == "condition":
            _threshold(ax, criticals[i], "critical", years[0] - 0.5)
        ax.set_ylim(*y_range)
        ax.set_xlim(years[0] - 0.5, x_max)
        if not many:
            _end_labels(ax, years[-1], labels, min_gap=0.075 * (y_range[1] - y_range[0]))
        n, n_sim = history.network[bridge, c], int(simulated[c].sum())
        if len(elements) < n_sim:
            count = f"{len(elements)} of {n} elements shown"
        elif n_sim < n:
            count = f"{n_sim} of {n} elements simulated"
        else:
            count = f"{n} element{'s' if n > 1 else ''}"
        ax.set_title(f"{names[c]} · {count}", loc="left", fontsize=9.5, color=INK)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=8.5, color=INK_SECONDARY)
        else:
            plt_setp_hidden(ax.get_yticklabels())
        if i + ncols >= len(categories):
            ax.set_xlabel("Year", fontsize=8.5, color=INK_SECONDARY)
        else:
            plt_setp_hidden(ax.get_xticklabels())

    # ---------------------------------------------------------------- legend and title
    key = INK_SECONDARY
    handles = [Line2D([], [], color=INK, linewidth=2.0, label="bridge (mean of categories)")]
    if several:
        handles.append(Line2D([], [], color=CONTEXT, linewidth=1.0, label="structural category"))
    handles.append(Line2D([], [], color=key, linewidth=1.5,
                          label="element (labelled by ID), estimated" if has_est else "element (labelled by ID), true"))
    if lower is not None:
        handles.append(Patch(facecolor=key, alpha=0.12, label="95% interval"))
    if true is not None:
        handles.append(Line2D([], [], color=key, linewidth=1.0, linestyle=(0, (1, 1.6)), label="true"))
    if inspected is not None:
        handles.append(Line2D([], [], linestyle="", marker="o", markersize=4.2, color=key,
                              markeredgecolor="white", label="inspection"))
    if show_interventions:
        handles += [Line2D([], [], linestyle="", marker=marker, markersize=size, color=key,
                           markeredgecolor="white", label=ACTION_NAMES[a])
                    for a, (marker, size) in ACTION_MARKERS.items()]
    handles.append(Line2D([], [], color=CRITICAL, linewidth=0.9, linestyle=(0, (4, 3)), label="threshold"))
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), max(4, int(width / 1.75))),
               frameon=False, fontsize=7.5, labelcolor=INK_SECONDARY, handlelength=1.8, columnspacing=1.4)
    level = meta["level"]
    fig.suptitle(f"Bridge {bridge + 1} · {quantity} of the structural elements over {len(years)} years "
                 f"({level} level)", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    return fig


def plot_network_health(history, kind="estimate", show_interventions=True, max_bridges=10, max_elements=10,
                        rank_by="mean", fig=None):
    """Heatmap of the condition of the simulated elements (rows) over the recorded years. Rows are grouped
    by bridge (the worst bridge at the top) and by structural category. Colour: red (deteriorated) - gray
    (functional condition) - blue (healthy).

    Args:
        history: a :class:`HealthHistory`.
        kind: 'estimate' or 'true'.
        max_bridges: number of worst bridges shown (None: all).
        max_elements: number of worst elements shown per bridge (None: all).
        rank_by: ranking of the worst structures: 'mean', 'final' or 'min' condition over the recorded years.
        fig: an existing matplotlib Figure to draw into (cleared); a new one is created by default.
    Returns:
        the matplotlib Figure.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D

    years = history.years
    if years.size == 0:
        raise ValueError("The history is empty: nothing has been recorded yet.")
    if kind == "estimate" and not history.has_estimates:
        kind = "true"
    meta, names = history.meta, history.meta["category_names"]
    simulated = history.simulated
    bridges = history.worst_bridges(max_bridges, rank_by)              # worst first
    rows, trimmed = [], False                                          # (bridge, category, element)
    for b in bridges:
        selected = history.worst_elements(b, max_elements, rank_by)
        trimmed |= len(selected) < simulated[b].sum()
        rows += sorted(((b, c, e) for c, e in selected), key=lambda r: history.layout.sort_key(*r))
    condition = history.condition(kind)[years]
    data = np.array([condition[:, b, c, e] for b, c, e in rows])
    action = np.array([history.action[years, b, c, e] for b, c, e in rows])
    n_simulated = len(history.simulated_bridges())

    fig = _new_figure(fig, (12.5, 1.5 + 0.17 * len(rows) + 0.25 * len(bridges)))
    ax = fig.add_subplot()
    cmap = LinearSegmentedColormap.from_list("health", HEALTH_COLORS)
    norm = TwoSlopeNorm(vmin=meta["min_condition"], vcenter=meta["functional_cond"], vmax=meta["max_condition"])
    x_edges = np.append(years - 0.5, years[-1] + 0.5)
    mesh = ax.pcolormesh(x_edges, np.arange(len(rows) + 1), data, cmap=cmap, norm=norm, shading="flat")
    ax.set_ylim(len(rows), 0)
    for k in range(1, len(rows)):                                 # separators: bridges, then categories
        if rows[k][0] != rows[k - 1][0]:
            ax.axhline(k, color="white", linewidth=3.0)
        elif rows[k][1] != rows[k - 1][1]:
            ax.axhline(k, color="white", linewidth=1.0)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels([f"B{b + 1} · {names[c]} · {history.layout.id(b, c, e)}" for b, c, e in rows], fontsize=6.5)
    ax.tick_params(axis="y", length=0, colors=INK_SECONDARY)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(CONTEXT)
    ax.set_xlabel("Year", fontsize=8.5, color=INK_SECONDARY)
    handles = []
    if show_interventions:
        for a, (marker, size) in ACTION_MARKERS.items():
            r, t = np.nonzero(action == a)
            if r.size:
                ax.plot(years[t], r + 0.5, linestyle="", marker=marker, markersize=size * 0.9, color=INK,
                        markeredgecolor="white", markeredgewidth=0.5)
            handles.append(Line2D([], [], linestyle="", marker=marker, markersize=size * 0.9, color=INK,
                                  markeredgecolor="white", label=ACTION_NAMES[a]))
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=7.5,
                   labelcolor=INK_SECONDARY)
    ticks = sorted({meta["min_condition"], meta["shutdown_cond"], meta["functional_cond"], meta["max_condition"]})
    cbar = fig.colorbar(mesh, ax=ax, ticks=ticks, fraction=0.025, pad=0.01)
    cbar.set_label(f"Condition ({kind})", fontsize=8.5, color=INK_SECONDARY)
    cbar.ax.tick_params(labelsize=7.5, colors=INK_SECONDARY, length=2)
    cbar.outline.set_visible(False)
    shown = (f"{len(bridges)} worst of {n_simulated} bridges" if len(bridges) < n_simulated else
             f"{len(bridges)} bridge{'s' if len(bridges) > 1 else ''}")
    fig.suptitle(f"Element condition over {len(years)} years · {shown} ({meta['level']} level)",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    if len(bridges) < n_simulated or trimmed:
        note = [f"ranked by {RANKINGS[rank_by]}; worst bridge at the top"]
        if trimmed:
            note.append(f"up to the {max_elements} worst elements per bridge")
        ax.set_title(" · ".join(note), loc="left", fontsize=8, color=INK_SECONDARY)
    return fig


def plt_setp_hidden(labels):
    for label in labels:
        label.set_visible(False)
