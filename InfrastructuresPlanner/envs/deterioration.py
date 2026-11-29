"""Deterioration module: true and estimated deterioration states of the structural elements.

Each element follows a kinematic model on the transformed condition scale

    x_t = [condition, speed, acceleration],    x_{t+1} = A x_t + w_t + intervention effect,

The estimated state is 6-dimensional: the kinematic state plus the 3 intervention effects. It is
tracked with a Kalman filter that is updated with the inspection data, and the deterioration speed is
constrained to be non-positive through PDF truncation. The element estimates are aggregated (Gaussian
mixture reduction) into structural-category, bridge and network states.

Array layout: element arrays are indexed ``[bridge, category, element, ...]``. Unused element slots (for
categories with fewer elements than the largest one) are kept at zero.
"""
import copy
import os

import numpy as np
import scipy.io as sio
import scipy.linalg as sp

from InfrastructuresPlanner.envs.utils import (MixtureEstimate, RegressionModel, SpaceTransformation,
                                               StateConstraints)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class DeteriorationModel:
    def __init__(self, params, dt=1):
        self.params = params
        self.network = params.network
        self.n_b, self.n_c = self.network.shape
        self.n_e_max = int(self.network.max())
        self.dt = dt

        # kinematic model
        self.A = np.array([[1, dt, (dt ** 2) / 2], [0, 1, dt], [0, 0, 1]])
        self.Fm = np.append(np.array([1, 0, 0]), np.zeros([1, 3]))   # observation matrix (condition)
        self.init_var = np.asarray(params.init_var)

        # pre-trained SSM-KR parameters: process noise and initial speed regression, per category
        self.ssm = sio.loadmat(os.path.join(DATA_DIR, 'Pretrained_SSMKR.mat'))['AllElemParams']
        Q_shape = np.array([[(dt ** 5) / 20, (dt ** 4) / 8, (dt ** 3) / 6],
                            [(dt ** 4) / 8, (dt ** 3) / 3, (dt ** 2) / 2],
                            [(dt ** 3) / 6, (dt ** 2) / 2, dt]])
        self.Q_cat = [self.ssm[j][1][0, 0] ** 2 * Q_shape for j in range(self.n_c)]
        self.Q_chol_cat = [np.linalg.cholesky(Q) for Q in self.Q_cat]
        self.Q_block_cat = [sp.block_diag(Q, np.zeros([3, 3])) for Q in self.Q_cat]   # noise of the 6-dim estimate
        # transition of the estimated state [kinematic state, intervention effect], without / with the
        # intervention effect added to the kinematic state
        self.Am_no_int = sp.block_diag(self.A, np.eye(3))
        self.Am_int = self.Am_no_int.copy()
        self.Am_int[0:3, 3:6] = np.eye(3)
        self.regression = RegressionModel()

        # condition-space transformation and its limits
        self.max_cond_original = np.array(float(params.max_condition))
        self.min_cond = np.array(float(params.min_condition))
        self.max_cond_decay = params.max_condition_decay
        self.ST = SpaceTransformation(params.n_transform, self.max_cond_original, self.min_cond)
        self.min_cond_tr, _ = self.ST.original_to_transformed(self.min_cond)
        self.ME = MixtureEstimate()

    # ================================================================== episode initialisation
    def reset(self):
        shape_c = (self.n_b, self.n_c)
        self.max_cond = np.array(float(self.params.max_condition))   # dynamic max. condition
        self._max_cond_key = None                                     # cache of max_cond_transformed()
        self.SC = StateConstraints()
        # aggregated true states
        self.c_cs = np.empty(shape_c + (3,))
        self.b_cs = np.empty((self.n_b, 3))
        self.net_cs = np.empty(3)
        # aggregated estimated states
        self.c_Ex = np.empty(shape_c + (3,))
        self.c_Var = np.empty(shape_c + (3, 3))
        self.b_Ex = np.empty((self.n_b, 3))
        self.b_Var = np.empty((self.n_b, 3, 3))
        self.net_Ex = np.empty(3)
        self.net_Var = np.empty((3, 3))

    def sample_initial_state(self, rng, x_init, fixed_start):
        """Sample [condition, speed, acceleration] for every element. The speed is drawn from the
        kernel-regression model conditioned on the element attributes and its initial condition."""
        initial_state = np.zeros([self.n_b, self.n_c, self.n_e_max, 3])
        p = self.params
        for i in range(self.n_b):
            for j in range(self.n_c):
                params = self.ssm[j][3][0, 0]
                Var_w0 = params[2][0, 0]
                init_ex, init_var = params[0], params[1]
                KernelType, X_ControlPoints, Kernel_l = params[3], params[4], params[5][0]
                for k in range(self.network[i, j]):
                    sample_state = x_init[0, :] + np.sqrt(x_init[1, :]) * rng.standard_normal(3)
                    # attributes of this element: [material, age, latitude, initial condition]
                    attributes = [p.material[j], p.age, p.latitude, sample_state[0]]
                    Kr = 1
                    for im in range(len(KernelType)):
                        Krv = self.regression.Kernel_Function(attributes[im], X_ControlPoints[:, im], Kernel_l[im],
                                                              KernelType[im, 0][0])
                        Kr = np.multiply(Kr, Krv)
                    AKr = np.divide(Kr, np.sum(Kr, 1))
                    det_speed_Ex = (AKr @ init_ex).item()
                    det_speed_std = np.sqrt(AKr @ init_var @ np.transpose(AKr) + Var_w0 ** 2).item()
                    if fixed_start:
                        sample_state[1] = det_speed_Ex
                    else:
                        sample_state[1] = rng.normal(det_speed_Ex, det_speed_std)
                    initial_state[i, j, k, :] = sample_state
        return initial_state

    def initialise_states(self, rng, initial_state):
        """True states and (biased) initial estimates."""
        self.cs = initial_state
        self.e_Ex = np.concatenate([np.zeros(self.cs.shape), np.zeros(self.cs.shape)], axis=3)
        self.e_Ex[:, :, :, 0:3] = self.cs * rng.uniform(0.85, 1.05)
        self.e_Ex[self.e_Ex[:, :, :, 1] > 0, 1] = 0
        self.e_Ex[:, :, :, 2] = 0
        self.e_Var = np.zeros([self.n_b, self.n_c, self.n_e_max, 6, 6])
        self.e_Var[:, :, :, :, :] = np.diag(self.init_var)

    def advance_year(self):
        self.max_cond = self.max_cond_decay * self.max_cond

    def max_cond_transformed(self):
        """Current max. condition on the transformed scale (cached: it changes once a year and when an
        element is replaced, but is needed at every element update)."""
        key = float(self.max_cond)
        if key != self._max_cond_key:
            self._max_cond_key = key
            self._max_cond_tr, _ = self.ST.original_to_transformed(self.max_cond)
        return self._max_cond_tr

    # ================================================================== true state
    def _propagate(self, rng, state, c, int_noise):
        process_noise = self.Q_chol_cat[c] @ rng.standard_normal(3)
        return self.A @ np.asarray(state).squeeze() + process_noise + int_noise

    def true_transition(self, rng, b, c, e, action, int_noise):
        """Advance the true state of element (b, c, e) by one year under ``action``.
        ``int_noise`` is the sampled true effect of a maintenance action (ignored for actions 0 and 4)."""
        cs = self.cs
        if action == 0:  # do nothing
            if cs[b, c, e, 0] <= self.min_cond_tr:
                # the element is at the lowest condition: every element of the category at or below it is
                # set to it (the mask is only built in this rare case: it costs O(elements) per element)
                n_e = self.network[b, c]
                cond_1 = cs[b, c, 0:n_e, 0] <= self.min_cond_tr
                if n_e < self.n_e_max:
                    check_1 = cs[b, c, :, 0] != 0
                    cond_1 = np.concatenate((cond_1, check_1[n_e:]))
                cs[b, c, cond_1, 0] = self.min_cond_tr
                next_state = cs[b, c, e, :]
            else:
                next_state = self._propagate(rng, cs[b, c, e, :], c, np.zeros(3))
                # resample until the deterioration speed/acceleration are physically plausible
                stall_counter, max_stall = 0, 50
                while next_state[1] > 0 or next_state[2] > 0.005:
                    stall_counter += 1
                    next_state = self._propagate(rng, cs[b, c, e, :], c, np.zeros(3))
                    if stall_counter > max_stall:
                        next_state[1] = -abs(next_state[1])
                        if next_state[2] > 0.005:
                            next_state[2] = -next_state[2]
        elif action < 4:  # maintain
            next_state = self._propagate(rng, cs[b, c, e, :], c, int_noise)
            max_cond = self.max_cond_transformed()
            if next_state[0] > 0.99 * max_cond:
                next_state[0] = 0.99 * max_cond
            if next_state[1] > 0:
                next_state[1] = cs[b, c, e, 1]
            if next_state[2] > 0.01:
                next_state[2] = cs[b, c, e, 2]
        else:  # replace
            self.max_cond = copy.copy(self.max_cond_original)
            max_cond = self.max_cond_transformed()
            next_state = np.array([max_cond, -0.1, -0.001])
        cs[b, c, e, :] = next_state

    # ================================================================== estimated state
    def estimate_transition(self, b, c, e, action, int_mu, int_Sigma, Q_int, y=np.nan, obs_var=None):
        """Kalman filter step for element (b, c, e): prediction under ``action`` (with the estimated
        intervention effect ``int_mu``/``int_Sigma``/``Q_int``), update with the inspection ``y`` of
        variance ``obs_var`` (if not NaN) and PDF truncation of the deterioration speed."""
        mu = copy.copy(self.e_Ex[b, c, e, :])
        var = copy.copy(self.e_Var[b, c, e, :, :])
        Am = self.Am_no_int if action in (0, 4) else self.Am_int
        all_noise = self.Q_block_cat[c] + Q_int
        mu[3:6] = int_mu
        var[3:6, 3:6] = int_Sigma
        if action != 4:
            mu_pred = Am @ mu
            var_pred = Am @ var @ Am.T + all_noise
        else:
            self.max_cond = copy.copy(self.max_cond_original)
            max_cond = self.max_cond_transformed()
            mu_pred = np.array([max_cond, -0.1, -0.001, 0, 0, 0])
            var_pred = np.diag([1, 0.025 ** 2, 0.0025 ** 2, 0, 0, 0])
        # update with the inspection data
        if not np.isnan(y):
            Fm = self.Fm[np.newaxis, :]
            er = y - (Fm @ mu_pred).item()
            var_xy = (Fm @ var_pred @ Fm.T).item() + obs_var
            Kg = var_pred @ Fm.T / var_xy
            mu_pred = mu_pred + Kg.squeeze() * er
            var_pred = (np.eye(6) - Kg @ Fm) @ var_pred
        # constrain the deterioration speed to be non-positive (PDF truncation)
        if mu_pred[1] + 2 * np.sqrt(var_pred[1, 1]) > 0:
            # after a maintenance action the speed cannot become worse than before it; this bound only
            # applies to this element and this update (the default bounds are used otherwise)
            bounds = np.array([mu[1], 0.0]) if (mu_pred[1] < mu[1] and action > 0) else None
            mu_out, var_out = self.SC.state_constraints(mu_pred, var_pred, bounds)
            if mu_out[1] != -np.inf:
                mu_pred, var_pred = mu_out, var_out
            else:
                mu_pred[1] = -1e-2
                mu_pred[2] = -1e-4
        # bound the condition to [min_cond, max_cond]
        max_cond = self.max_cond_transformed()
        mu_pred[0] = np.clip(mu_pred[0], self.min_cond_tr, max_cond)
        if mu_pred[1] == -np.inf:
            mu_pred[1] = mu[1]
        self.e_Ex[b, c, e, :] = mu_pred
        self.e_Var[b, c, e, :, :] = var_pred

    # ================================================================== aggregation
    def update_category(self, b, c):
        n_e = self.network[b, c]
        weights = np.ones(n_e) / n_e
        Ex_c, Var_c = self.ME.gaussian_mixture(weights, self.e_Ex[b, c], self.e_Var[b, c])
        self.c_Ex[b, c, :] = Ex_c[0:3]
        self.c_Var[b, c, :, :] = Var_c[0:3, 0:3]
        self.c_cs[b, c, :] = np.mean(self.cs[b, c, 0:n_e], axis=0)

    def update_bridge(self, b):
        weights = np.ones(self.n_c) / self.n_c
        Ex_b, Var_b = self.ME.gaussian_mixture(weights, self.c_Ex[b], self.c_Var[b])
        self.b_Ex[b, :] = Ex_b
        self.b_Var[b, :, :] = Var_b
        self.b_cs[b, :] = np.mean(self.c_cs[b, 0:self.n_c], axis=0)

    def update_network(self):
        weights = np.ones(self.n_b) / self.n_b
        self.net_Ex, self.net_Var = self.ME.gaussian_mixture(weights, self.b_Ex, self.b_Var)
        self.net_cs = np.mean(self.b_cs, axis=0)

    # ================================================================== states on the original scale
    def to_original(self, state_tr):
        """[condition, speed] from the transformed to the original condition scale."""
        state = np.zeros(state_tr.shape[0])
        state[0] = self.ST.transformed_to_original(state_tr[0])
        state[1] = self.ST.transformed_to_original_speed(state_tr[0], state_tr[1], 1.0)[0]
        return state

    def element_state(self, b, c, e, deterministic):
        src = self.cs if deterministic else self.e_Ex
        return self.to_original(copy.deepcopy(src[b, c, e, 0:2]))

    def category_state(self, b, c, deterministic, variability=True):
        """([condition, speed], variability between the elements of the category). With
        ``variability=False`` the variability (O(elements)) is not computed and None is returned instead."""
        n_e = self.network[b, c]
        src, state_tr = (self.cs, self.c_cs[b, c, 0:2]) if deterministic else (self.e_Ex, self.c_Ex[b, c, 0:2])
        spread = np.std(src[b, c, 0:n_e, 0]) if variability else None
        return self.to_original(copy.deepcopy(state_tr)), spread

    def bridge_state(self, b, deterministic):
        """([condition, speed], variability between the structural categories of the bridge)."""
        if deterministic:
            state_tr, variability = self.b_cs[b, 0:2], np.std(self.c_cs[b, 0:self.n_c, 0])
        else:
            state_tr, variability = self.b_Ex[b, 0:2], np.sqrt(self.b_Var[b, 0, 0])
        return self.to_original(copy.deepcopy(state_tr)), variability

    def network_state(self, deterministic):
        """([condition, speed], variability between the bridges)."""
        if deterministic:
            state_tr, variability = self.net_cs[0:2], np.std(self.b_cs[:, 0])
        else:
            state_tr, variability = self.net_Ex[0:2], np.std(self.b_Ex[:, 0])
        return self.to_original(copy.deepcopy(state_tr)), variability

    def condition(self, level, deterministic, b=0, c=0, e=0):
        """Condition on the transformed scale of an element / category / bridge / the network."""
        if level == 'element':
            return (self.cs if deterministic else self.e_Ex)[b, c, e, 0]
        if level == 'category':
            return (self.c_cs if deterministic else self.c_Ex)[b, c, 0]
        if level == 'bridge':
            return (self.b_cs if deterministic else self.b_Ex)[b, 0]
        return (self.net_cs if deterministic else self.net_Ex)[0]

    def element_condition_std(self, b, c, e, deterministic):
        """1-sigma uncertainty of the estimated element condition on the original scale."""
        if deterministic:
            return 0.0
        mu = self.e_Ex[b, c, e, 0]
        std = np.sqrt(self.e_Var[b, c, e, 0, 0])
        return float(self.ST.transformed_to_original(mu + std) - self.ST.transformed_to_original(mu - std)) / 2

    def level_state(self, level, deterministic, b=0, c=0, e=0):
        """(estimate, covariance, true state) of [condition, speed, acceleration] on the transformed scale."""
        if level == 'element':
            ex, var, true = self.e_Ex[b, c, e][0:3], self.e_Var[b, c, e][0:3, 0:3], self.cs[b, c, e][0:3]
        elif level == 'category':
            ex, var, true = self.c_Ex[b, c], self.c_Var[b, c], self.c_cs[b, c]
        elif level == 'bridge':
            ex, var, true = self.b_Ex[b], self.b_Var[b], self.b_cs[b]
        else:
            ex, var, true = self.net_Ex[0:3], self.net_Var[0:3, 0:3], self.net_cs[0:3]
        if deterministic:
            return true, np.zeros((3, 3)), true
        return ex, var, true
