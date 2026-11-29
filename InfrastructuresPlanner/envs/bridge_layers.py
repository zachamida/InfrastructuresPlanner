"""Layered health heatmap of a bridge.

The bridge is drawn as a stack of layers, one per structural category (the top layer first, see
``InfraParameters.layer_order``). Each element is a cell placed at its location in its layer (part of the
bridge length and lane, see ``layout.py``), labelled with its ID and coloured by its condition: red
(deteriorated), gray (functional condition), blue (healthy). A timeline below shows the condition of the
whole bridge.

Layers may hold hundreds of elements: a lane with more elements than fit groups consecutive elements into
one cell coloured by the worst of them (``max_cells``), and the worst element of each layer whose elements
cannot all be labelled is outlined and named next to the layer (``mark_worst``).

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
MIN_CELL_PT = 9.0               # narrowest cell drawn by default (points); denser lanes group their elements


def interactive_backend():
    """True if matplotlib can open and update a window (needed for the live view)."""
    import matplotlib
    backend = matplotlib.get_backend().lower()
    return not (backend in ("agg", "pdf", "ps", "svg", "pgf", "cairo", "template") or "inline" in backend)


class _WorstMarker:
    """Outline of the worst element of a layer and its label (ID and condition)."""

    def __init__(self, elements, outline, text, placeholder):
        self.elements, self.outline, self.text, self.placeholder = elements, outline, text, placeholder


class BridgeLayerView:
    """Layered heatmap of one bridge, updated year by year with :meth:`update`.

    Layers can hold hundreds of elements. A lane with more elements than fit (``max_cells``) groups
    consecutive elements into one cell, coloured by the worst of them, and the layers whose elements are not
    all labelled show their worst element: outlined in the heatmap and named next to the layer.

    Args:
        history: a ``HealthHistory`` (it may still be recording, for the live view).
        bridge: bridge index (0-based).
        kind: 'estimate' or 'true' condition.
        show_ids: label the cells with the element IDs (when they fit).
        show_interventions: mark the elements that received an intervention in the displayed year.
        timeline: show the condition of the whole bridge below the layers.
        fig: an existing matplotlib Figure to draw into (cleared); a new one is created by default.
        max_cells: largest number of cells drawn in a lane: 'auto' (as many as fit, about 9 points per cell:
            65 at the default width), a number, or None to draw every element whatever its width.
        mark_worst: outline and name the worst element of each layer: 'auto' (layers whose elements are not
            all labelled with their ID), True (every layer) or False.
    """

    def __init__(self, history, bridge=0, kind="estimate", show_ids=True, show_interventions=True, timeline=True,
                 fig=None, max_cells="auto", mark_worst="auto"):
        from matplotlib.collections import PatchCollection
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle
        from matplotlib.transforms import blended_transform_factory, offset_copy

        if not 0 <= bridge < history.network.shape[0]:
            raise ValueError(f"bridge must be in [0, {history.network.shape[0] - 1}]")
        if mark_worst not in ("auto", True, False):
            raise ValueError("mark_worst must be 'auto', True or False")
        self.history, self.bridge = history, bridge
        self.kind = "true" if (kind == "true" or not history.has_estimates) else "estimate"
        meta, layout, names = history.meta, history.layout, history.meta["category_names"]
        self.layout = layout
        n_layers = len(layout.layer_order)
        main_height = LAYER_HEIGHT_IN * n_layers
        self.fig = fig = _new_figure(fig, (11.0, 1.4 + main_height + (1.5 if timeline else 0.0)))
        if timeline:
            grid = fig.add_gridspec(2, 1, height_ratios=[main_height, 1.15])
            self.ax, self.ax_time = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        else:
            self.ax, self.ax_time = fig.add_subplot(), None
        ax = self.ax
        width_pt = fig.get_size_inches()[0] * 0.74 * 72          # approximate width of the layer axes
        if max_cells == "auto":
            max_cells = max(10, int(width_pt / MIN_CELL_PT))
        elif max_cells is not None:
            max_cells = int(max_cells)
            if max_cells < 1:
                raise ValueError("max_cells must be >= 1, 'auto' or None")
        self.max_cells = max_cells

        # ---------------------------------------------------------------- cells
        # A cell is an element, or k consecutive elements of a lane with more than max_cells elements. The
        # elements are stored flat, cell after cell and layer after layer (np.fmin.reduceat gives the worst
        # condition of each cell).
        rects, bounds, linewidths, anchors = [], [], [], []
        flat_c, flat_e, starts, cell_of_flat = [], [], [], []
        label_cells, self.label_texts = [], []
        self.index, self.members = [], []                       # (c, first element), (c, elements) per cell
        layer_info = {}                     # c -> (flat slice, (min, max) elements per cell, all labelled)
        min_cell_pt = np.inf
        for c in layout.layer_order:
            rank, lanes = layout.layer_rank(c), layout.n_lanes(bridge, c)
            lane_height = 0.84 / lanes
            by_lane = {}
            for e in range(history.network[bridge, c]):
                by_lane.setdefault(layout.location(bridge, c, e).lane, []).append(e)
            first, sizes, all_labelled = len(flat_c), set(), True
            for lane in sorted(by_lane):
                elements = sorted(by_lane[lane], key=lambda e: layout.sort_key(bridge, c, e))
                n = len(elements)
                per_cell = 1 if max_cells is None else -(-n // min(n, max_cells))        # ceil(n / cells)
                # -(-n // per_cell) groups of consecutive elements, balanced (sizes differ by at most one)
                edges = np.linspace(0, n, -(-n // per_cell) + 1).round().astype(int)
                for i0, i1 in zip(edges[:-1], edges[1:]):
                    group = elements[i0:i1]
                    sizes.add(len(group))
                    locs = [layout.location(bridge, c, e) for e in group]
                    start, end = min(loc.start for loc in locs), max(loc.end for loc in locs)
                    span_pt = (end - start) * width_pt
                    min_cell_pt = min(min_cell_pt, span_pt)
                    inset = min(0.002, 0.08 * (end - start))      # gap between cells, never wider than the cell
                    x0, width = start + inset, end - start - 2 * inset
                    y0 = rank + 0.08 + lane * lane_height
                    cell = len(rects)
                    rects.append(Rectangle((x0, y0 + 0.01), width, lane_height - 0.02))
                    bounds.append((x0, y0 + 0.01, width, lane_height - 0.02))
                    linewidths.append(min(1.5, 0.1 * span_pt))
                    anchors.append((x0 + width - min(0.012, width / 2), y0 + 0.24 * lane_height))
                    self.index.append((c, group[0]))
                    self.members.append((c, group))
                    starts.append(len(flat_c))
                    flat_c += [c] * len(group)
                    flat_e += group
                    cell_of_flat += [cell] * len(group)
                    fits = (len(group) == 1 and width * width_pt >= 7.0 * 0.62 * len(locs[0].id) + 6 and
                            lane_height * LAYER_HEIGHT_IN * 72 >= 9.0)
                    if show_ids and fits:
                        label_cells.append(cell)
                        self.label_texts.append(ax.text(x0 + width / 2, y0 + lane_height / 2, locs[0].id,
                                                        ha="center", va="center", fontsize=7.0, color=DARK_TEXT))
                    else:
                        all_labelled = False
            layer_info[c] = (slice(first, len(flat_c)), (min(sizes), max(sizes)), all_labelled)
        self.flat_c, self.flat_e = np.array(flat_c, dtype=int), np.array(flat_e, dtype=int)
        self.cell_starts, self.cell_of_flat = np.array(starts, dtype=int), np.array(cell_of_flat, dtype=int)
        self.cell_bounds = bounds
        self.label_cells = np.array(label_cells, dtype=int)
        self.texts = [None] * len(rects)                        # ID label of each cell (None: not labelled)
        for cell, text in zip(label_cells, self.label_texts):
            self.texts[cell] = text
        anchors = np.array(anchors, dtype=float).reshape(-1, 2)
        self.anchor_x, self.anchor_y = anchors[:, 0], anchors[:, 1]

        self.cmap = LinearSegmentedColormap.from_list("health", HEALTH_COLORS)
        self.cmap.set_bad("white")
        self.norm = TwoSlopeNorm(vmin=meta["min_condition"], vcenter=meta["functional_cond"],
                                 vmax=meta["max_condition"])
        self.cells = PatchCollection(rects, cmap=self.cmap, norm=self.norm, edgecolor="white", linewidths=linewidths)
        self.cells.set_array(np.full(len(rects), np.nan))
        ax.add_collection(self.cells)
        simulated = history.simulated[bridge]
        cell_simulated = np.maximum.reduceat(simulated[self.flat_c, self.flat_e], self.cell_starts)
        hidden = [Rectangle(b[:2], b[2], b[3]) for b, sim in zip(bounds, cell_simulated) if not sim]
        if hidden:
            ax.add_collection(PatchCollection(hidden, facecolor="none", edgecolor=CONTEXT, linewidth=0,
                                              hatch=NOT_SIMULATED_HATCH, zorder=2))
            for cell, text in zip(label_cells, self.label_texts):
                if not cell_simulated[cell]:
                    text.set_bbox(dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.2"))
                    text.set_zorder(3)

        # ---------------------------------------------------------------- layer labels and worst elements
        ax.set_xlim(0, 1)
        ax.set_ylim(n_layers, 0)                               # top layer at the top
        base = blended_transform_factory(ax.transAxes, ax.transData)
        pad = ax.yaxis.get_major_ticks()[0].get_pad() if ax.yaxis.get_major_ticks() else 3.5
        self.worst, labels = {}, []
        for c in layout.layer_order:
            elements, _, all_labelled = layer_info[c]
            n = int(history.network[bridge, c])
            if not (mark_worst is True or (mark_worst == "auto" and not all_labelled)):
                labels.append(names[c])
                continue
            labels.append(f"{names[c]} ({n})")
            # below the layer name: ID and condition of the worst element, which is outlined in the heatmap
            text = ax.text(0, layout.layer_rank(c) + 0.5, "", ha="right", va="top", fontsize=7, color=INK_SECONDARY,
                           transform=offset_copy(base, fig, x=-pad, y=-5.5, units="points"))
            outline = Rectangle((0, 0), 0, 0, fill=False, edgecolor=INK, linewidth=1.3, zorder=4, visible=False)
            ax.add_patch(outline)
            longest = max((layout.id(bridge, c, e) for e in range(n)), key=len)
            self.worst[c] = _WorstMarker(elements, outline, text, f"worst {longest} · 100")
        ax.set_yticks(np.arange(n_layers) + 0.5)
        ax.set_yticklabels(labels, fontsize=8.5, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["start", "25%", "50%", "75%", "end"])
        ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(CONTEXT)
        ax.set_xlabel("Position along the bridge", fontsize=8.5, color=INK_SECONDARY)
        grouped = []
        for c in layout.layer_order:
            low, high = layer_info[c][1]
            if high > 1:
                grouped.append(f"{names[c]} {low}" if low == high else f"{names[c]} {low}-{high}")
        if grouped:
            ax.set_title("Grouped layers, elements per cell: " + " · ".join(grouped) +
                         ". Each cell shows its worst element.", loc="left", fontsize=8, color=INK_SECONDARY)

        ticks = sorted({meta["min_condition"], meta["shutdown_cond"], meta["functional_cond"], meta["max_condition"]})
        cbar = fig.colorbar(self.cells, ax=ax, ticks=ticks, fraction=0.025, pad=0.01)
        cbar.set_label(f"Condition ({self.kind})", fontsize=8.5, color=INK_SECONDARY)
        cbar.ax.tick_params(labelsize=7.5, colors=INK_SECONDARY, length=2)
        cbar.outline.set_visible(False)

        # ---------------------------------------------------------------- interventions of the year
        self.glyphs = {}
        handles = []
        scale = min(1.0, max(0.6, min_cell_pt / 13.0))         # smaller glyphs on narrow cells
        if show_interventions:
            for a, (marker, size) in ACTION_MARKERS.items():
                self.glyphs[a], = ax.plot([], [], linestyle="", marker=marker, markersize=size * scale, color=INK,
                                          markeredgecolor="white", markeredgewidth=0.6, zorder=5)
                handles.append(Line2D([], [], linestyle="", marker=marker, markersize=size * scale, color=INK,
                                      markeredgecolor="white", label=ACTION_NAMES[a] + " (this year)"))
        if not (history.simulated[bridge] | ~history.element_mask[bridge]).all():
            handles.append(Patch(facecolor="white", edgecolor=CONTEXT, hatch=NOT_SIMULATED_HATCH,
                                 label="not simulated at this level"))
        if self.worst:
            handles.append(Patch(facecolor="white", edgecolor=INK, linewidth=1.3, label="worst element of the layer"))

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
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles) if len(handles) <= 5 else 3,
                       frameon=False, fontsize=7.5, labelcolor=INK_SECONDARY)
        self.title = fig.suptitle("", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")

    def freeze_layout(self):
        """Compute the layout once and keep it: later frames only change colours and data (much faster).
        The labels of the worst elements are laid out at their longest, so that no later label is cut."""
        current = [(marker.text, marker.text.get_text()) for marker in self.worst.values()]
        for marker in self.worst.values():
            marker.text.set_text(marker.placeholder)
        self.fig.canvas.draw()
        self.fig.set_layout_engine("none")
        for text, value in current:
            text.set_text(value)

    def update(self, year):
        """Show ``year`` (a recorded year of the history); returns the updated artists."""
        h, b = self.history, self.bridge
        simulated = h.simulated[b]
        values = h.condition_at(year, b, self.kind)[self.flat_c, self.flat_e]
        values[~simulated[self.flat_c, self.flat_e]] = np.nan
        cell_values = np.fmin.reduceat(values, self.cell_starts)          # worst element of each cell
        self.cells.set_array(cell_values)
        if self.label_texts:
            shown = cell_values[self.label_cells]
            luminance = self.cmap(self.norm(shown))[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
            for text, value, lum in zip(self.label_texts, shown, luminance):
                text.set_color(INK_SECONDARY if np.isnan(value) else (DARK_TEXT if lum > 0.55 else LIGHT_TEXT))
        actions = np.maximum.reduceat(h.action[year, b][self.flat_c, self.flat_e], self.cell_starts)
        for a, glyph in self.glyphs.items():
            chosen = actions == a                                            # most intensive action of the cell
            glyph.set_data(self.anchor_x[chosen], self.anchor_y[chosen])
        artists = [self.cells, *self.glyphs.values(), *self.label_texts]
        for c, marker in self.worst.items():
            layer = values[marker.elements]
            if np.isnan(layer).all():
                marker.outline.set_visible(False)
                marker.text.set_text("")
            else:
                j = marker.elements.start + int(np.nanargmin(layer))
                marker.outline.set_bounds(*self.cell_bounds[self.cell_of_flat[j]])
                marker.outline.set_visible(True)
                marker.text.set_text(f"worst {self.layout.id(b, c, int(self.flat_e[j]))} · {values[j]:.0f}")
            artists += [marker.outline, marker.text]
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
