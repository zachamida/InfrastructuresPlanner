"""Intervention module: effects of maintenance and replacement actions and their bookkeeping.

Actions: 0 do nothing, 1-3 maintenance of increasing intensity, 4 replacement.

* The **effectiveness** of a maintenance action depends on the time since the same action was last
  applied to the element: right after an intervention, repeating it brings little; once its effect has
  worn off, repeating it brings the full effect. It is read from the service-life CDFs in
  ``data/service_life.mat`` (one curve per action for the condition and one for the speed, sampled every
  ``InfraParameters.service_life_step`` years).
* The **true effect** (used to simulate the true state) is drawn from ``int_true``/``int_true_var``; the
  **estimated effect** (used by the Kalman filter) is ``int_Ex``/``int_var``/``int_Q``. Both are scaled by
  the same effectiveness.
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
        # covariance of the estimated effect of each maintenance action (symmetrised: a covariance matrix
        # must be symmetric, and the tabulated values differ in the last decimal for action 3)
        int_var = np.asarray(params.int_var)
        self.int_var = (int_var + np.swapaxes(int_var, 1, 2)) / 2
        self.int_Q = np.asarray(params.int_Q)
        self.CDF = sio.loadmat(os.path.join(DATA_DIR, 'service_life.mat'))['CDF']
        self.service_life_step = params.service_life_step
        n_b, n_c = params.network.shape
        self.shape = (n_b, n_c, int(params.network.max()), N_ACTIONS)

    def reset(self):
        self.history = self.total_years * np.ones(self.shape)   # years since each action (capped)
        self.counts = np.zeros(self.shape)                       # number of times each action was applied
        self.act_timer = 0
        self.act_timer_on = 1

    def new_year(self):
        self.act_timer_on = 1

    # ------------------------------------------------------------------ effects
    def effectiveness(self, b, c, e, action):
        """(condition, speed) share of the effect of ``action`` on element (b, c, e), from the years since
        the same action was last applied. 1 for a first application and for actions 0 and 4."""
        if not 0 < action < 4:
            return 1.0, 1.0
        # ``history`` holds the years since the action as of the element's previous update; one more
        # year has passed when the element is processed again
        since = self.history[b, c, e, action]
        if since >= self.total_years:          # never applied during the episode
            return 1.0, 1.0
        years = since + 1
        alphas = []
        for curve in (self.CDF[0, action - 1][0], self.CDF[0, action + 2][0]):   # condition, speed
            alphas.append(float(curve[min(int(round(years / self.service_life_step)), curve.size - 1)]))
        return tuple(alphas)

    def sample_true_effect(self, rng, c, action, alpha=(1.0, 1.0)):
        """True effect [condition, speed, acceleration] of a maintenance action (1-3) on an element of
        category ``c``, with effectiveness ``alpha`` = (condition, speed)."""
        true_mu = copy.copy(self.int_true[c][action - 1, :])
        true_std = np.sqrt(self.int_true_var[action - 1, :])
        scale = np.array([alpha[0], alpha[1], 1.0])
        return true_mu * scale + true_std * scale * rng.standard_normal(3)

    def estimated_effect(self, c, action, alpha=(1.0, 1.0)):
        """(mean, covariance, process noise) of the intervention effect assumed by the estimator."""
        if action == 0 or action == 4:
            return np.zeros(3), np.zeros([3, 3]), np.zeros([6, 6])
        D = np.diag([alpha[0], alpha[1], 1.0])
        int_mu = D @ self.int_Ex[c][action - 1]
        int_Sigma = D @ self.int_var[action - 1] @ D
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
