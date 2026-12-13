"""Inspection module: noisy visual inspections of the true element conditions.

Each bridge is inspected every ``inspection_frq`` years (and in year 1), an interval it draws at reset from
``frequency_range`` (upper bound excluded; set from ``InfraParameters.inspection_interval``). An inspection
campaign is carried out by one inspector drawn from a pool of inspectors with different error standard deviations
(``InfraParameters.n_inspectors`` and ``inspector_error_std``).
"""
import numpy as np


class InspectionModel:
    def __init__(self, network, n_inspectors=223, error_std_range=(1, 6), frequency_range=(3, 4)):
        self.network = network
        self.n_e_max = int(network.max())   # buffers fit the largest category of any bridge
        self.n_inspectors = n_inspectors
        self.error_std_range = error_std_range
        self.frequency_range = frequency_range

    def reset(self, rng):
        n_b = self.network.shape[0]
        self.inspection_frq = rng.integers(*self.frequency_range, n_b)
        self.inspector_std = np.c_[np.arange(0, self.n_inspectors),                 # inspector ID | error std.
                                   rng.uniform(*self.error_std_range, self.n_inspectors)]
        self.inspector = np.nan
        self.y = np.full((self.network.shape[1], self.n_e_max), np.nan)
        # latest inspection of every element [bridge, category, element] (kept across campaigns)
        shape = self.network.shape + (self.n_e_max,)
        self.last_value = np.full(shape, np.nan)   # inspection value (transformed scale)
        self.last_var = np.full(shape, np.nan)     # error variance of the inspection
        self.last_year = np.full(shape, -1)        # ``current_year`` of the step in which it was made

    def inspect(self, rng, b, c, e, true_condition, current_year, new_campaign):
        """Record the inspection of element (b, c, e) in ``self.y[c, e]`` (NaN when not inspected)."""
        if new_campaign:
            self.inspector = rng.integers(1, self.inspector_std[:, 0].max(), 1)
            self.y = np.full((self.network.shape[1], self.n_e_max), np.nan)
        if (np.mod(current_year, self.inspection_frq[b]) == 0 and current_year != 0) or current_year == 1:
            error_std = self.inspector_std[self.inspector, 1].item()
            self.y[c, e] = true_condition + rng.normal(0.0, error_std)
            self.last_value[b, c, e] = self.y[c, e]
            self.last_var[b, c, e] = error_std ** 2
            self.last_year[b, c, e] = current_year
        else:
            self.y[c, e] = np.nan

    def observation(self, c, e):
        """(inspection value, its error variance) of element (c, e) of the current campaign."""
        y = self.y[c, e]
        if np.isnan(y):
            return y, None
        return y, self.inspector_std[self.inspector, 1].item() ** 2
