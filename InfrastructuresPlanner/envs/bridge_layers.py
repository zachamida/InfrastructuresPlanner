"""Layered health heatmap of a bridge.

The bridge is drawn as a stack of layers, one per structural category (the top layer first, see
``InfraParameters.layer_order``). Each element is a cell placed at its location in its layer (part of the
bridge length and lane, see ``layout.py``), labelled with its ID and coloured by its condition: red
(deteriorated), gray (functional condition), blue (healthy). A timeline below shows the condition of the
whole bridge.

The heatmap changes over time and can be shown in three ways:

    plot_bridge_layers(history, bridge=0, year=40)               # one year (static figure)
    animate_bridge_layers(history, bridge=0, save_path="b1.gif") # replay of the episode (GIF / HTML / MP4)
    RecordBridgeHealth(env, live=True)                           # live window while the agent acts

Only the cell colours, the intervention glyphs, the timeline and the title change from one year to the
next, so updating the view is cheap.
"""
import os
import warnings

import numpy as np

from InfrastructuresPlanner.envs.parameters import ACTION_NAMES
from InfrastructuresPlanner.envs.visualization import (ACTION_MARKERS, CONTEXT, HEALTH_COLORS, INK, INK_SECONDARY,
                                                       _new_figure, _style_axes, _threshold)

NOT_SIMULATED_HATCH = "////"     # unsimulated cells: white with gray hatching (distinct from any condition)
DARK_TEXT, LIGHT_TEXT = "#0b0b0b", "#ffffff"
LAYER_HEIGHT_IN = 0.62          # height of one layer (inches)


def interactive_backend():
    """True if matplotlib can open and update a window (needed for the live view)."""
    import matplotlib
    backend = matplotlib.get_backend().lower()
    return not (backend in ("agg", "pdf", "ps", "svg", "pgf", "cairo", "template") or "inline" in backend)


class BridgeLayerView:
    """Layered heatmap of one bridge, updated year by year with :meth:`update`.

    Args:
        history: a ``HealthHistory`` (it may still be recording, for the live view).
        bridge: bridge index (0-based).
        kind: 'estimate' or 'true' condition.
        show_ids: label the cells with the element IDs (when they fit).
        show_interventions: mark the elements that received an intervention in the displayed year.
        timeline: show the condition of the whole bridge below the layers.
        fig: an existing matplotlib Figure to draw into (cleared); a new one is created by default.
    """

    def __init__(self, history, bridge=0, kind="estimate", show_ids=True, show_interventions=True, timeline=True,
                 fig=None):
        from matplotlib.collections import PatchCollection
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle

        if not 0 <= bridge < history.network.shape[0]:
            raise ValueError(f"bridge must be in [0, {history.network.shape[0] - 1}]")
        self.history, self.bridge = history, bridge
        self.kind = "true" if (kind == "true" or not history.has_estimates) else "estimate"
        meta, layout, names = history.meta, history.layout, history.meta["category_names"]
        n_layers = len(layout.layer_order)
        main_height = LAYER_HEIGHT_IN * n_layers
        self.fig = fig = _new_figure(fig, (11.0, 1.4 + main_height + (1.5 if timeline else 0.0)))
        if timeline:
            grid = fig.add_gridspec(2, 1, height_ratios=[main_height, 1.15])
            self.ax, self.ax_time = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        else:
            self.ax, self.ax_time = fig.add_subplot(), None
        ax = self.ax

        # ---------------------------------------------------------------- one cell per element
        cells, self.index, self.anchors, self.texts = [], [], [], []
        width_in = fig.get_size_inches()[0] * 0.74            # approximate width of the layer axes
        for c in layout.layer_order:
            rank, lanes = layout.layer_rank(c), layout.n_lanes(bridge, c)
            lane_height = 0.84 / lanes
            for e in sorted(range(history.network[bridge, c]), key=lambda e: layout.sort_key(bridge, c, e)):
                loc = layout.location(bridge, c, e)
                x0, width = loc.start + 0.002, loc.end - loc.start - 0.004
                y0 = rank + 0.08 + loc.lane * lane_height
                cells.append(Rectangle((x0, y0 + 0.01), width, lane_height - 0.02))
                self.index.append((c, e))
                self.anchors.append((x0 + width - 0.012, y0 + 0.24 * lane_height))
                fits = (width * width_in * 72 >= 7.0 * 0.62 * len(loc.id) + 6 and
                        lane_height * LAYER_HEIGHT_IN * 72 >= 9.0)
                if show_ids and fits:
                    self.texts.append(ax.text(x0 + width / 2, y0 + lane_height / 2, loc.id, ha="center",
                                              va="center", fontsize=7.0, color=DARK_TEXT))
                else:
                    self.texts.append(None)
        self.cmap = LinearSegmentedColormap.from_list("health", HEALTH_COLORS)
        self.cmap.set_bad("white")
        self.norm = TwoSlopeNorm(vmin=meta["min_condition"], vcenter=meta["functional_cond"],
                                 vmax=meta["max_condition"])
        self.cells = PatchCollection(cells, cmap=self.cmap, norm=self.norm, edgecolor="white", linewidth=1.5)
        self.cells.set_array(np.full(len(cells), np.nan))
        ax.add_collection(self.cells)
        simulated = history.simulated[bridge]
        hidden = [cell for cell, (c, e) in zip(cells, self.index) if not simulated[c, e]]
        if hidden:
            ax.add_collection(PatchCollection([Rectangle(r.get_xy(), r.get_width(), r.get_height()) for r in hidden],
                                              facecolor="none", edgecolor=CONTEXT, linewidth=0,
                                              hatch=NOT_SIMULATED_HATCH, zorder=2))
            for text, (c, e) in zip(self.texts, self.index):
                if text is not None and not simulated[c, e]:
                    text.set_bbox(dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.2"))
                    text.set_zorder(3)

        ax.set_xlim(0, 1)
        ax.set_ylim(n_layers, 0)                               # top layer at the top
        ax.set_yticks(np.arange(n_layers) + 0.5)
        ax.set_yticklabels([names[c] for c in layout.layer_order], fontsize=8.5, color=INK)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["start", "25%", "50%", "75%", "end"])
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(CONTEXT)
        ax.set_xlabel("Position along the bridge", fontsize=8.5, color=INK_SECONDARY)

        ticks = sorted({meta["min_condition"], meta["shutdown_cond"], meta["functional_cond"], meta["max_condition"]})
        cbar = fig.colorbar(self.cells, ax=ax, ticks=ticks, fraction=0.025, pad=0.01)
        cbar.set_label(f"Condition ({self.kind})", fontsize=8.5, color=INK_SECONDARY)
        cbar.ax.tick_params(labelsize=7.5, colors=INK_SECONDARY, length=2)
        cbar.outline.set_visible(False)

        # ---------------------------------------------------------------- interventions of the year
        self.glyphs = {}
        handles = []
        if show_interventions:
            for a, (marker, size) in ACTION_MARKERS.items():
                self.glyphs[a], = ax.plot([], [], linestyle="", marker=marker, markersize=size, color=INK,
                                          markeredgecolor="white", markeredgewidth=0.6, zorder=5)
                handles.append(Line2D([], [], linestyle="", marker=marker, markersize=size, color=INK,
                                      markeredgecolor="white", label=ACTION_NAMES[a] + " (this year)"))
        if not (history.simulated[bridge] | ~history.element_mask[bridge]).all():
            handles.append(Patch(facecolor="white", edgecolor=CONTEXT, hatch=NOT_SIMULATED_HATCH,
                                 label="not simulated at this level"))

        # ---------------------------------------------------------------- bridge timeline
        if self.ax_time is not None:
            at = self.ax_time
            _style_axes(at)
            first = int(history.years[0]) if history.years.size else 1
            at.set_xlim(first - 0.5, meta["total_years"] + 0.5)
            at.set_ylim(meta["shutdown_cond"] - 5, meta["max_condition"] + 1)
            _threshold(at, meta["shutdown_cond"], f"shutdown ({meta['shutdown_cond']:g})", first - 0.5)
            self.history_line, = at.plot([], [], color=CONTEXT, linewidth=1.2)
            self.progress_line, = at.plot([], [], color=INK, linewidth=2.0, solid_capstyle="round")
            self.cursor = at.axvline(first, color=INK_SECONDARY, linewidth=0.8)
            at.set_ylabel("Condition", fontsize=8.5, color=INK_SECONDARY)
            at.set_xlabel("Year", fontsize=8.5, color=INK_SECONDARY)
            at.set_title("Whole bridge (mean of its layers)", loc="left", fontsize=9, color=INK)
        if handles:
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False,
                       fontsize=7.5, labelcolor=INK_SECONDARY)
        self.title = fig.suptitle("", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")

    def freeze_layout(self):
        """Compute the layout once and keep it: later frames only change colours and data (much faster)."""
        self.fig.canvas.draw()
        self.fig.set_layout_engine("none")

    def update(self, year):
        """Show ``year`` (a recorded year of the history); returns the updated artists."""
        h, b = self.history, self.bridge
        simulated = h.simulated[b]
        condition = h.condition_at(year, b, self.kind)
        values = np.array([condition[c, e] if simulated[c, e] else np.nan for c, e in self.index])
        self.cells.set_array(values)
        colours = self.cmap(self.norm(values))
        for text, value, colour in zip(self.texts, values, colours):
            if text is not None:
                luminance = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]
                text.set_color(INK_SECONDARY if np.isnan(value) else (DARK_TEXT if luminance > 0.55 else LIGHT_TEXT))
        actions = h.action[year, b]
        for a, glyph in self.glyphs.items():
            points = [anchor for (c, e), anchor in zip(self.index, self.anchors) if actions[c, e] == a]
            glyph.set_data([p[0] for p in points], [p[1] for p in points])
        artists = [self.cells, *self.glyphs.values(), *[t for t in self.texts if t is not None]]
        if self.ax_time is not None:
            years = h.years
            series = h.bridge_mean(b, "condition", self.kind) if simulated.any() else np.full(len(h.recorded), np.nan)
            self.history_line.set_data(years, series[years])
            shown = years[years <= year]
            self.progress_line.set_data(shown, series[shown])
            self.cursor.set_xdata([year, year])
            artists += [self.history_line, self.progress_line, self.cursor]
        self.title.set_text(f"Bridge {b + 1} · year {year} · {self.kind} condition of each layer "
                            f"({h.meta['level']} level)")
        return artists + [self.title]


def plot_bridge_layers(history, bridge=0, year=None, kind="estimate", fig=None, **kwargs):
    """Layered health heatmap of ``bridge`` in ``year`` (default: the last recorded year)."""
    if history.years.size == 0:
        raise ValueError("The history is empty: nothing has been recorded yet.")
    view = BridgeLayerView(history, bridge, kind, fig=fig, **kwargs)
    year = int(history.years[-1]) if year is None else int(year)
    if not history.recorded[year]:
        raise ValueError(f"Year {year} was not recorded; recorded years: {history.years[0]}-{history.years[-1]}")
    view.update(year)
    return view.fig


def animate_bridge_layers(history, bridge=0, kind="estimate", interval=200, save_path=None, fps=5, dpi=100,
                          **kwargs):
    """Animation of the layered health heatmap of ``bridge`` over the recorded years.

    Args:
        interval: delay between frames when displayed (milliseconds).
        save_path: optional file: ``.gif`` (Pillow), ``.html`` (interactive player) or ``.mp4`` (needs ffmpeg).
        fps, dpi: frame rate and resolution of the saved file.
        kwargs: options of :class:`BridgeLayerView` (``show_ids``, ``show_interventions``, ``timeline``).
    Returns:
        the ``matplotlib.animation.FuncAnimation`` (in a notebook: ``HTML(anim.to_jshtml())``).
    """
    from matplotlib import animation
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if history.years.size == 0:
        raise ValueError("The history is empty: nothing has been recorded yet.")
    ext = None if save_path is None else os.path.splitext(str(save_path))[1].lower()
    if ext is not None and ext not in (".gif", ".html", ".mp4", ".m4v", ".mov"):
        raise ValueError("save_path must end with .gif, .html or .mp4")
    if ext in (".mp4", ".m4v", ".mov") and not animation.writers.is_available("ffmpeg"):
        raise RuntimeError("Saving a video needs ffmpeg; save a .gif or .html instead.")
    view = BridgeLayerView(history, bridge, kind, **kwargs)
    if type(view.fig.canvas).__name__ == "FigureCanvasBase":
        FigureCanvasAgg(view.fig)
    view.update(int(history.years[0]))
    view.freeze_layout()
    anim = animation.FuncAnimation(view.fig, view.update, frames=[int(y) for y in history.years],
                                   interval=interval, blit=False, repeat=False)
    if ext == ".gif":
        anim.save(save_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    elif ext == ".html":
        with open(save_path, "w") as f:
            f.write(anim.to_jshtml(fps=fps))
    elif ext is not None:
        anim.save(save_path, writer="ffmpeg", fps=fps, dpi=dpi)
    return anim


class LiveBridgeLayers:
    """Window showing the layered heatmap of a bridge while an episode is being recorded."""

    def __init__(self, bridge=None, every=1):
        self.bridge, self.every = bridge, max(1, int(every))
        self.fig, self.view = None, None
        self.enabled = interactive_backend()
        if not self.enabled:
            warnings.warn("The live view needs an interactive matplotlib backend (a window); it is disabled. "
                          "Replay the episode with animate_bridge_layers() instead.", stacklevel=3)

    def start(self, history, year):
        if not self.enabled:
            return
        import matplotlib.pyplot as plt
        bridge = self.bridge if self.bridge is not None else (history.simulated_bridges() or [0])[0]
        if self.fig is None or not plt.fignum_exists(self.fig.number):
            self.fig = plt.figure(figsize=(11.0, 6.6))
        self.view = BridgeLayerView(history, bridge, fig=self.fig)
        self.view.update(year)
        self.view.freeze_layout()
        plt.show(block=False)
        plt.pause(0.001)

    def refresh(self, year, force=False):
        if self.view is None or not (force or year % self.every == 0):
            return
        import matplotlib.pyplot as plt
        self.view.update(year)
        self.fig.canvas.draw_idle()
        plt.pause(0.001)
