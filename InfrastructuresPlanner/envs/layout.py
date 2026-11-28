"""Layout module: structural categories as layers of a bridge, and the location and ID of each element.

A bridge is seen as a stack of layers, one per structural category (by default, from the top: guardrail,
pavement, slabs, beams, front walls and wing walls; see ``InfraParameters.layer_order``). Each element has a
location in its layer:

* ``start`` / ``end``: the part of the bridge length it covers, as fractions of the length from the start
  of the bridge (0) to its end (1);
* ``lane``: the row within the layer, for elements side by side (e.g. parallel girders, left and right
  guardrails).

Its ID tells where it is, e.g. ``SL-02`` is the second slab from the start of the bridge.

Locations are assigned automatically (the elements of a layer split the bridge length into equal parts, in
order, in a single lane) unless they are given in ``InfraParameters.element_layout``, keyed by
``(bridge, category)`` or by ``category`` (every bridge). An entry is an ID (automatic position), a tuple
``(id, start, end)`` or ``(id, start, end, lane)``, or a dict with these keys::

    InfraParameters(network=..., element_layout={
        (0, "Front Wall"): [("FW-north", 0.0, 0.1), ("FW-south", 0.9, 1.0)],
        "Guardrail": [("GR-left", 0.0, 1.0, 0), ("GR-right", 0.0, 1.0, 1)],
        (1, "Slabs"): ["SL-A", "SL-B"],
    })
"""
from dataclasses import dataclass

import numpy as np

from InfrastructuresPlanner.envs.parameters import CATEGORY_NAMES, DEFAULT_LAYER_ORDER, LAYER_CODES


@dataclass(frozen=True)
class ElementLocation:
    id: str
    start: float          # fraction of the bridge length where the element starts (0: start of the bridge)
    end: float            # fraction of the bridge length where it ends (1: end of the bridge)
    lane: int = 0         # row within the layer

    def as_list(self):
        return [self.id, self.start, self.end, self.lane]


def auto_locations(category, n):
    """``n`` elements splitting the bridge length into equal parts, numbered from the start of the bridge."""
    code = LAYER_CODES[CATEGORY_NAMES[category]]
    digits = max(2, len(str(n)))
    return [ElementLocation(f"{code}-{k + 1:0{digits}d}", k / n, (k + 1) / n) for k in range(n)]


def _category_index(category):
    if isinstance(category, str):
        if category not in CATEGORY_NAMES:
            raise ValueError(f"Unknown structural category {category!r}; expected one of {CATEGORY_NAMES}")
        return CATEGORY_NAMES.index(category)
    c = int(category)
    if not 0 <= c < len(CATEGORY_NAMES):
        raise ValueError(f"Category index must be in [0, {len(CATEGORY_NAMES) - 1}], got {c}")
    return c


def _parse_entry(entry, auto):
    if isinstance(entry, ElementLocation):
        return entry
    if isinstance(entry, str):
        return ElementLocation(entry, auto.start, auto.end, 0)
    if isinstance(entry, dict):
        return ElementLocation(str(entry["id"]), float(entry.get("start", auto.start)),
                               float(entry.get("end", auto.end)), int(entry.get("lane", 0)))
    values = list(entry)
    if len(values) not in (3, 4):
        raise ValueError(f"A location is an ID, (id, start, end) or (id, start, end, lane); got {entry!r}")
    return ElementLocation(str(values[0]), float(values[1]), float(values[2]),
                           int(values[3]) if len(values) == 4 else 0)


class BridgeLayout:
    """Layers and element locations of every bridge of the network.

    Args:
        network: (n_bridges, n_categories) number of elements per structural category.
        layer_order: category names from the top layer to the bottom one.
        element_layout: manual locations / IDs (see the module documentation).
    """

    def __init__(self, network, layer_order=DEFAULT_LAYER_ORDER, element_layout=None):
        self.network = np.asarray(network, dtype=int)
        n_b, n_c = self.network.shape
        if sorted(layer_order) != sorted(CATEGORY_NAMES):
            raise ValueError(f"layer_order must contain every structural category once: {CATEGORY_NAMES}")
        self.layer_order = [CATEGORY_NAMES.index(name) for name in layer_order]    # category indices, top first
        self._rank = {c: r for r, c in enumerate(self.layer_order)}
        self.locations = [[auto_locations(c, self.network[b, c]) for c in range(n_c)] for b in range(n_b)]
        for key, entries in (element_layout or {}).items():
            if isinstance(key, tuple):
                bridge, category = key
                bridges = [int(bridge)]
            else:
                category, bridges = key, range(n_b)
            c = _category_index(category)
            for b in bridges:
                if not 0 <= b < n_b:
                    raise ValueError(f"element_layout refers to bridge {b}, but the network has {n_b} bridges")
                n = self.network[b, c]
                if len(entries) != n:
                    raise ValueError(f"element_layout gives {len(entries)} locations for {CATEGORY_NAMES[c]} of "
                                     f"bridge {b}, which has {n} elements")
                auto = self.locations[b][c]
                self.locations[b][c] = [_parse_entry(entry, auto[k]) for k, entry in enumerate(entries)]
        self._finalise()

    def _finalise(self):
        self._index = {}
        for b, bridge in enumerate(self.locations):
            for c, layer in enumerate(bridge):
                for e, loc in enumerate(layer):
                    if not loc.id:
                        raise ValueError(f"Empty element ID in {CATEGORY_NAMES[c]} of bridge {b}")
                    if not 0 <= loc.start < loc.end <= 1:
                        raise ValueError(f"Element {loc.id}: need 0 <= start < end <= 1, got {loc.start}, {loc.end}")
                    if loc.lane < 0:
                        raise ValueError(f"Element {loc.id}: the lane must be >= 0")
                    if (b, loc.id) in self._index:
                        raise ValueError(f"Duplicate element ID {loc.id!r} in bridge {b}")
                    self._index[(b, loc.id)] = (c, e)
                by_lane = {}
                for loc in layer:
                    by_lane.setdefault(loc.lane, []).append(loc)
                for lane, locs in by_lane.items():
                    locs = sorted(locs, key=lambda l: l.start)
                    for first, second in zip(locs, locs[1:]):
                        if second.start < first.end - 1e-9:
                            raise ValueError(f"Elements {first.id} and {second.id} overlap in lane {lane} of "
                                             f"{CATEGORY_NAMES[c]} (bridge {b}); place them in different lanes")

    # ------------------------------------------------------------------ queries
    def location(self, b, c, e):
        return self.locations[b][c][e]

    def id(self, b, c, e):
        return self.locations[b][c][e].id

    def find(self, element_id, bridge=0):
        """(category, element) indices of the element ``element_id`` of ``bridge``."""
        try:
            return self._index[(bridge, element_id)]
        except KeyError:
            raise KeyError(f"No element {element_id!r} in bridge {bridge}") from None

    def layer_rank(self, c):
        """Position of category ``c`` in the stack of layers (0: top layer)."""
        return self._rank[c]

    def n_lanes(self, b, c):
        return 1 + max((loc.lane for loc in self.locations[b][c]), default=0)

    def sort_key(self, b, c, e):
        """Order of the elements: by layer (top first), then along the bridge, then by lane."""
        loc = self.locations[b][c][e]
        return self._rank[c], loc.start, loc.lane, e

    # ------------------------------------------------------------------ persistence
    def to_meta(self):
        return {"layer_order": [CATEGORY_NAMES[c] for c in self.layer_order],
                "locations": [[[loc.as_list() for loc in layer] for layer in bridge] for bridge in self.locations]}

    @classmethod
    def from_meta(cls, meta, network):
        """Layout saved by :meth:`to_meta` (automatic layout when ``meta`` is None)."""
        if meta is None:
            return cls(network)
        layout = cls(network, meta["layer_order"])
        layout.locations = [[[ElementLocation(str(i), float(s), float(t), int(l)) for i, s, t, l in layer]
                             for layer in bridge] for bridge in meta["locations"]]
        layout._finalise()
        return layout
