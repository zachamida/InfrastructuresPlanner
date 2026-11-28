"""Intervention module: effects of maintenance and replacement actions and their bookkeeping.

Actions: 0 do nothing, 1-3 maintenance of increasing intensity, 4 replacement.

* The **true effect** of a maintenance action (used to simulate the true state) is drawn from
  ``int_true``/``int_true_var``. Its magnitude decays with the time since the same action was last
  applied, following the service-life CDFs in ``data/service_life.mat``.
* The **estimated effect** (used by the Kalman filter) is ``int_Ex``/``int_var``/``int_Q``, scaled by the
  same effectiveness factors.
* The module tracks, per element, the years since each action was applied (``history``), the number of
  times each action was applied (``counts``), and the years since the last intervention (``act_timer``).
"""
import copy
import os

import numpy as np
import scipy.io as sio

from InfrastructuresPlanner.envs.parameters import N_ACTIONS

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class InterventionModel:
    def __init__(self, params, total_years):
        self.params = params
        self.total_years = total_years
        self.int_true = np.asarray(params.int_true)
        self.int_true_var = np.asarray(params.int_true_var)
        self.int_Ex = np.asarray(params.int_Ex)
        self.int_var = np.asarray(params.int_var)
        self.int_Q = np.asarray(params.int_Q)
        self.CDF = sio.loadmat(os.path.join(DATA_DIR, 'service_life.mat'))['CDF']
        n_b, n_c = params.network.shape
        self.shape = (n_b, n_c, int(params.network.max()), N_ACTIONS)

    def reset(self):
        self.history = self.total_years * np.ones(self.shape)   # years since each action (capped)
        self.counts = np.zeros(self.shape)                       # number of times each action was applied
        self.alpha1 = 1   # effectiveness factor on the condition
        self.alpha2 = 1   # effectiveness factor on the speed
        self.act_timer = 0
        self.act_timer_on = 1

    def new_year(self):
        self.act_timer_on = 1

    # ------------------------------------------------------------------ effects
    def sample_true_effect(self, rng, b, c, e, action, current_year):
        """True effect [condition, speed, acceleration] of a maintenance action (1-3) on element (b, c, e)."""
        true_mu = copy.copy(self.int_true[c][action - 1, :])
        true_Sigma = np.diag(self.int_true_var[action - 1, :])
        # the effectiveness decays with the time since the same intervention
        if self.history[b, c, e, action] != self.total_years:
            ind_year = (current_year - self.history[b, c, e, action]) * 2
            ind_year = min(ind_year, self.CDF[0, action - 1].size - 1)
            self.alpha1 = self.CDF[0, action - 1][0, int(ind_year)]
            self.alpha2 = self.CDF[0, action + 2][0, int(ind_year)]
            true_mu[0], true_Sigma[0, 0] = true_mu[0] * self.alpha1, true_Sigma[0, 0] * self.alpha1 ** 2
            true_mu[1], true_Sigma[1, 1] = true_mu[1] * self.alpha2, true_Sigma[1, 1] * self.alpha2 ** 2
        # true_Sigma is diagonal
        return true_mu + np.sqrt(np.diag(true_Sigma)) * rng.standard_normal(3)

    def estimated_effect(self, c, action):
        """(mean, covariance, process noise) of the intervention effect assumed by the estimator."""
        if action == 0 or action == 4:
            return np.zeros(3), np.zeros([3, 3]), np.zeros([6, 6])
        int_mu = copy.copy(self.int_Ex[c][action - 1])
        int_Sigma = copy.copy(np.diag(self.int_var[0][action - 1]))
        int_mu[0], int_Sigma[0, 0] = int_mu[0] * self.alpha1, int_Sigma[0, 0] * self.alpha1 ** 2
        int_mu[1], int_Sigma[1, 1] = int_mu[1] * self.alpha2, int_Sigma[1, 1] * self.alpha2 ** 2
        return int_mu, int_Sigma, self.int_Q[action - 1]

    # ------------------------------------------------------------------ bookkeeping
    def record_history(self, b, c, e, action):
        """Advance the years-since-action counters of element (b, c, e) and register ``action``."""
        hist = self.history[b, c, e, :]
        hist += 1
        np.minimum(hist, self.total_years, out=hist)
        if action != 4:
            hist[action] = 0
        else:
            hist[:] = self.total_years

    def count(self, b, c, e, action):
        if action > 0 and self.act_timer_on:
            self.act_timer = 0
            self.act_timer_on = 0
        elif self.act_timer_on:
            self.act_timer += 1
        self.counts[b, c, e, action] += 1

    def limit_exceeded(self, b, c, e, scale):
        """True if an action was applied more often than allowed (2, 4, 8, 16 times ``scale`` for actions 4..1)."""
        counts = self.counts[b, c, e]
        return int(counts[4] > 2 * scale or counts[3] > 4 * scale or counts[2] > 8 * scale or counts[1] > 16 * scale)

    def years_since_last_action(self):
        return float(min(self.act_timer, self.total_years))

    def goal_to_action_index(self, goal, c, deterministic):
        """Smallest action whose expected condition improvement covers ``goal`` (fraction of 75 points)."""
        int_ref = self.int_true if deterministic else self.int_Ex
        thresholds = [int_ref[c][2][0] / 75, int_ref[c][1][0] / 75, int_ref[c][0][0] / 75, 0]
        for index_a, th in zip((4, 3, 2, 1), thresholds):
            if goal > th:
                return index_a
        return 0
