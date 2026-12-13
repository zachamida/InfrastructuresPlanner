"""Model parameters of the InfraPlanner environment.

All tables are indexed by structural category in the order of ``CATEGORY_NAMES`` and, where relevant, by
action: 0 do nothing, 1-3 maintenance (increasing intensity), 4 replacement.

Pass a modified :class:`InfraParameters` to ``InfraPlannerEnv(params=...)`` to change, e.g., the network
topology (number of bridges and of elements per structural category).
"""
from dataclasses import dataclass, field

import numpy as np

CATEGORY_NAMES = ("Beams", "Front Wall", "Slabs", "Guardrail", "Wing Wall", "Pavement")
N_CATEGORIES = len(CATEGORY_NAMES)
ACTION_NAMES = ("do nothing", "maintenance (low)", "maintenance (medium)", "maintenance (high)", "replace")
N_ACTIONS = len(ACTION_NAMES)
# structural categories as layers of a bridge, from the top layer to the bottom one
DEFAULT_LAYER_ORDER = ("Guardrail", "Pavement", "Slabs", "Beams", "Front Wall", "Wing Wall")
# prefix of the element IDs of each layer (e.g. SL-02: second slab from the start of the bridge)
LAYER_CODES = {"Beams": "BM", "Front Wall": "FW", "Slabs": "SL", "Guardrail": "GR", "Wing Wall": "WW",
               "Pavement": "PV"}


def _array(values):
    return field(default_factory=lambda: np.array(values, dtype=float))


@dataclass
class InfraParameters:
    # ------------------------------------------------------------------ network topology
    # network[b, c] = number of structural elements of category c in bridge b
    network: np.ndarray = field(default_factory=lambda: np.array([[2, 2, 3, 2, 4, 3],
                                                                   [2, 2, 2, 2, 2, 2]]))
    # structural categories as layers of a bridge (from the top), and manual element locations / IDs
    # (see layout.py; by default the elements of a layer split the bridge length into equal parts)
    layer_order: tuple = DEFAULT_LAYER_ORDER
    element_layout: dict = None
    # structural attributes used by the regression model of the initial deterioration speed
    material: tuple = (8, 5, 1, 3, 6, 3)   # material index per category
    age: float = 50
    latitude: float = 48.7664

    # ------------------------------------------------------------------ condition scale
    max_condition: float = 100          # max. health condition u_t (restored by a replacement)
    min_condition: float = 25           # min. health condition
    max_condition_decay: float = 0.999  # yearly decay of the max. reachable condition
    n_transform: int = 4                # order of the condition-space transformation (2 ** n)
    # min. acceptable functional state of a bridge [condition, variability between categories]
    b_min_functional_state: tuple = (85, 15)
    # initial variance of the estimated state [condition, speed, acceleration, intervention effects x3]
    init_var: np.ndarray = _array([3 ** 2, 0.1 ** 2, 0.005 ** 2, 1, 1, 1])

    # ------------------------------------------------------------------ interventions
    # expected effect [condition, speed, acceleration] of actions 1-3 used by the estimator
    int_Ex: np.ndarray = _array([[[0.5, 0.169, 1e-2], [8.023, 0.189, 1e-2], [18.117, 0.179, 1e-2]],
                                 [[0.1, 0.169, 1e-2], [18.407, 0.199, 1e-3], [21.28, 0.495, 1e-4]],
                                 [[1.894, 0.532, 3.1e-4], [11.358, 0.4, 1e-4], [20.632, 0.802, 0.004]],
                                 [[0.2, 0.169, 1e-2], [9.354, 0.499, 1e-4], [13.683, 0.054, 1e-4]],
                                 [[0.3, 0.169, 1e-2], [8.023, 0.189, 1e-2], [18.663, 0.263, 1e-4]],
                                 [[8.023, 0.189, 1e-2], [20.933, 0.187, 2e-2], [27.071, 0.505, 2e-2]]])
    int_var: np.ndarray = _array([[[8.28e-05, 2.65e-07, -5.29e-08],
                                   [2.65e-07, 0.00030, 1.75e-05],
                                   [-5.29e-08, 1.75e-05, 0.00012]],
                                  [[0.37, 0.00087, -8.52e-05],
                                   [0.00087, 0.0048, 2.62e-05],
                                   [-8.52e-05, 2.62e-05, 0.00013]],
                                  [[0.18, 0.00027, -0.0017],
                                   [0.00027, 0.00029, 1.45e-05],
                                   [-0.0018, 1.45e-05, 0.00052]]])
    # process noise added by actions 1-3 to the estimated state
    int_Q: np.ndarray = field(default_factory=lambda: np.square(np.array([np.diag([1.39, 0.01, 0.045] * 2),
                                                                         np.diag([3.533, 0.0747, 0.047] * 2),
                                                                         np.diag([3.768, 0.0227, 0.0499] * 2)])))
    # true effect (mean and variance) of actions 1-3 used to simulate the true state
    int_true: np.ndarray = _array([[[0.5, 0.2, 1e-2], [7.5, 0.3, 1e-2], [18.75, 0.4, 1e-2]],
                                   [[0.1, 0.2, 1e-2], [19, 0.2, 1e-3], [20.5, 0.4, 1e-4]],
                                   [[1, 0.5, 3.1e-4], [12, 0.4, 1e-4], [20, 0.8, 0.004]],
                                   [[0.25, 0.169, 1e-2], [9.0, 0.5, 1e-4], [14.0, 0.1, 1e-4]],
                                   [[0.25, 0.18, 1e-2], [8, 0.17, 1e-2], [17, 0.27, 1e-4]],
                                   [[8, 0.19, 1e-2], [20, 0.18, 2e-2], [28, 0.50, 2e-2]]])
    int_true_var: np.ndarray = _array([[10 ** -8, 0.05 ** 2, 10 ** -10],
                                       [2 ** 2, 0.1 ** 2, 10 ** -8],
                                       [4 ** 2, 0.15 ** 2, 10 ** -8]])
    # years between two points of the service-life curves (data/service_life.mat) that give the
    # effectiveness of repeating a maintenance action as a function of the time since it was last applied
    service_life_step: float = 0.5

    # ------------------------------------------------------------------ inspections
    # years between two inspection campaigns of a bridge (every bridge is also inspected in the first year):
    # an integer, or an inclusive range (low, high) from which each bridge draws its own interval at reset
    inspection_interval: object = 3
    n_inspectors: int = 223                 # pool of synthetic inspectors, one drawn per inspection campaign
    # range of the inspectors' error standard deviation, on the transformed condition scale
    inspector_error_std: tuple = (1, 6)

    # ------------------------------------------------------------------ rewards
    shutdown_cond: float = 35
    shutdown_speed: float = -2
    functional_cond: float = 70
    # critical [condition, speed] per category
    critical_state: tuple = ((50, -1.8), (50, -1.8), (50, -1.8), (45, -1.8), (45, -1.8), (45, -1.8))
    action_costs: np.ndarray = _array([[0, -0.025, -0.075, -0.15, -0.40], [0, -0.075, -0.2, -0.3, -0.45],
                                       [0, -0.2, -0.3, -0.45, -0.50], [0, -0.01, -0.05, -0.075, -0.1],
                                       [0, -0.07, -0.15, -0.3, -0.50], [0, -0.15, -0.35, -0.45, -1]])
    action_costs_fixed: np.ndarray = _array([[0, -0.1, -0.8, -0.8, -2], [0, -0.2, -0.5, -0.8, -2],
                                             [0, -0.3, -0.6, -0.8, -2], [0, -0.05, -0.15, -0.2, -0.4],
                                             [0, -0.2, -0.5, -0.9, -2.5], [0, -0.5, -0.5, -0.7, -1.5]])
    action_costs_const: np.ndarray = _array([350, 200, 100, 100, 100, 100])

    # ------------------------------------------------------------------ budget
    max_budget: float = 10
    min_budget: float = 0.5

    def __post_init__(self):
        self.network = np.asarray(self.network, dtype=int)
        if self.network.ndim == 3 and self.network.shape[2] == 1:   # v1 layout [[[2], [2], ...], ...]
            self.network = self.network[:, :, 0]
        if self.network.ndim != 2 or self.network.shape[1] != N_CATEGORIES:
            raise ValueError(f"network must have shape (n_bridges, {N_CATEGORIES}), got {self.network.shape}")
        if np.any(self.network < 1):
            raise ValueError("every structural category needs at least one element")
        if self.service_life_step <= 0:
            raise ValueError("service_life_step must be positive")
        self.inspection_interval = self._interval_range(self.inspection_interval)
        if int(self.n_inspectors) != self.n_inspectors or self.n_inspectors < 3:
            raise ValueError(f"n_inspectors must be an integer >= 3, got {self.n_inspectors}")
        self.n_inspectors = int(self.n_inspectors)
        low, high = (float(v) for v in self.inspector_error_std)
        if not 0 < low <= high:
            raise ValueError(f"inspector_error_std must be (low, high) with 0 < low <= high, got {self.inspector_error_std}")
        self.inspector_error_std = (low, high)
        from InfrastructuresPlanner.envs.layout import BridgeLayout
        BridgeLayout(self.network, self.layer_order, self.element_layout)   # validates the layout

    @staticmethod
    def _interval_range(value):
        """Inspection interval as an inclusive range (low, high) of whole years >= 1."""
        values = np.atleast_1d(np.asarray(value, dtype=float))
        if values.size == 1:
            values = np.repeat(values, 2)
        if values.size != 2 or np.any(values != np.round(values)) or values[0] < 1 or values[0] > values[1]:
            raise ValueError("inspection_interval must be a whole number of years >= 1, or a range (low, high) of "
                             f"whole years with 1 <= low <= high, got {value!r}")
        return int(values[0]), int(values[1])

    @property
    def n_bridges(self):
        return self.network.shape[0]
