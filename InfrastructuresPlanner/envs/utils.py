"""Numerical utilities used by the InfraPlanner environment.

    MixtureEstimate     : Gaussian mixture reduction (aggregate element -> category -> bridge states)
    SpaceTransformation : transformation between the bounded condition scale and the unbounded
                          space where the kinematic model operates
    RegressionModel     : kernel regression used to initialise deterioration speeds
    StateConstraints    : PDF truncation that keeps the deterioration speed non-positive
"""
import math

import numpy as np
import scipy.special as sc


class MixtureEstimate:
    def gaussian_mixture(self, weight, mu, var):
        """Moment-match a mixture of ``weight.size`` Gaussians (the first ``weight.size`` rows of mu/var)."""
        n = weight.size
        mu, var = mu[:n], var[:n]
        mu_mix = np.einsum("i,ij->j", weight, mu)
        diff = mu - mu_mix
        var_mix = np.einsum("i,ijk->jk", weight, var) + np.einsum("i,ij,ik->jk", weight, diff, diff)
        return mu_mix, var_mix


class SpaceTransformation:
    """Vectorised transformation between the original condition scale [lower, upper] and the
    transformed (unbounded) space. Numerically equivalent to the v1 scalar implementation."""

    def __init__(self, n, upper_limit, lower_limit):
        self.n = 2 ** n
        self.upper_limit = float(upper_limit)
        self.lower_limit = float(lower_limit)
        self.max_x = sc.gammaincinv(1 / self.n, 0.999) ** (1 / self.n)
        span = self.upper_limit - self.lower_limit
        self.max_range = span - span / self.max_x
        self.tr_low = self.lower_limit - self.max_range
        self.tr_high = self.upper_limit + self.max_range
        self.mid = span / 2 + self.lower_limit

    # linear maps (the v1 code used two-point scipy interp1d objects)
    def _s_to_tr(self, s):          # [-max_x, max_x] -> [tr_low, tr_high]
        return self.tr_low + (s + self.max_x) * (self.tr_high - self.tr_low) / (2 * self.max_x)

    def _tr_to_s(self, y_tr):       # [tr_low, tr_high] -> [-max_x, max_x]
        return -self.max_x + (y_tr - self.tr_low) * (2 * self.max_x) / (self.tr_high - self.tr_low)

    def original_to_transformed(self, y_original):
        y = np.asarray(y_original, dtype=float)
        a = 1 / self.n
        y_s = 2 * (y - self.lower_limit) / (self.upper_limit - self.lower_limit) - 1
        with np.errstate(invalid="ignore"):
            pos = np.minimum(sc.gammaincinv(a, np.minimum(y_s, 0.999).clip(0, None)) ** a, self.max_x)
            neg = -np.minimum(sc.gammaincinv(a, np.minimum(np.abs(y_s), 1.0)) ** a, self.max_x)
        y_tr_s = np.where(y > self.mid, pos, np.where(y < self.mid, neg, 0.0))
        y_tr_s = np.where(np.isnan(y), np.nan, y_tr_s)
        return self._s_to_tr(y_tr_s), y_tr_s

    def transformed_to_original(self, y_trans):
        y_trans = np.clip(np.asarray(y_trans, dtype=float), self.tr_low, self.tr_high)
        y_s = np.clip(self._tr_to_s(y_trans), -self.max_x, self.max_x)
        g = np.sign(y_s) * sc.gammainc(1 / self.n, np.abs(y_s) ** self.n)
        return self.lower_limit + (g + 1) * (self.upper_limit - self.lower_limit) / 2

    def transformed_to_original_speed(self, mu, mu_dot, var_dot):
        mu = np.clip(np.asarray(mu, dtype=float), self.tr_low, self.tr_high)
        mu_dot = np.asarray(mu_dot, dtype=float)
        std_dot = np.sqrt(np.asarray(var_dot, dtype=float))
        dg = self.derivative_g(self._tr_to_s(mu), self.n)
        return (mu_dot * dg,
                (mu_dot + std_dot) * dg, (mu_dot - std_dot) * dg,
                (mu_dot + 2 * std_dot) * dg, (mu_dot - 2 * std_dot) * dg)

    @staticmethod
    def derivative_g(x, n):
        return n * np.exp(-x ** n) / sc.gamma(1 / n)


class RegressionModel:
    def CalculateDistance(self, XN, XM):
        return np.sum(np.power(XN, 2)) - 2 * ((XN * np.transpose([XM])).squeeze()) + np.power(XM, 2)

    def Kernel_Function(self, x, y, Param, KernelType):
        N = np.size(x)
        M = np.shape(y)[0]
        if KernelType == 'RBF':
            K = np.exp(-0.5 * self.CalculateDistance(np.divide(x, Param), np.divide(y, Param)))
        elif KernelType == 'AAK':
            # Aitchison and Aitken (1976) unordered discrete kernel
            h = Param
            num_levels = len(np.unique(y))
            K = np.multiply(np.ones((N, M)), h) / (num_levels - 1)
            K[0, np.where(y == x)[0]] = (1 - h)
        elif KernelType == 'Matern12':
            K = np.exp(-np.sqrt(self.CalculateDistance(x / Param, y / Param)))
        elif KernelType == 'Matern32':
            K = np.sqrt(3) * np.sqrt(self.CalculateDistance(x / Param, y / Param))
            K = np.multiply((1 + K), np.exp(-K))
        elif KernelType == 'Matern52':
            K = np.sqrt(5) * np.sqrt(self.CalculateDistance(x / Param, y / Param))
            K = np.multiply(1 + np.multiply(K, (1 + K / 3)), np.exp(-K))
        elif KernelType == 'Laplace':
            K = np.exp(-np.sqrt(self.CalculateDistance(x, y)) / (2 * Param ** 2))
        elif KernelType == 'Polynomial':
            a, b = Param[1], Param[2]   # order, constant
            K = np.power(x @ np.transpose([y]) + b, a)
        elif KernelType == 'Linear':
            K = x @ np.transpose([y])
        else:
            raise ValueError(f"Unknown kernel type: {KernelType}")
        return K


class StateConstraints:
    """Truncate the Gaussian state so that the deterioration speed lies in [d[0], d[1]].

    Only one state coordinate (the speed, selected by D[0]) is constrained, so the PDF-truncation
    of Simon (2010) reduces to the closed form
        mu'  = mu + m * g,      Var' = Var + (s2 - 1) * g g^T,      g = Var D0^T / std(speed)
    where (m, s2) are the mean and variance of a standard normal truncated to the scaled bounds.
    (Equivalent to the SVD + Gram-Schmidt formulation used in v1.)
    """

    def __init__(self):
        self.D = np.array([[0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
        self.d = np.array([-50.0, 0])

    def state_constraints(self, mu_kf, var_kf, bounds=None):
        """Truncate the speed to ``bounds`` = [lower, upper] (default ``self.d``)."""
        d = self.d if bounds is None else bounds
        d0 = self.D[0, :]
        std_trunc = np.sqrt(d0 @ var_kf @ d0)
        c_trunc = (d[0] - d0 @ mu_kf) / std_trunc
        d_trunc = (d[1] - d0 @ mu_kf) / std_trunc
        mu, sigma = truncated_std_normal_moments(c_trunc, d_trunc)
        g = var_kf @ d0 / std_trunc
        return mu_kf + mu * g, var_kf + (sigma - 1) * np.outer(g, g)


_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _exp_half_sq(x):
    """exp(-x^2 / 2), 0 at +-inf."""
    return 0.0 if math.isinf(x) else math.exp(-x * x / 2)


def _x_exp_half_sq(x):
    """x exp(-x^2 / 2), 0 at +-inf."""
    return 0.0 if math.isinf(x) else x * math.exp(-x * x / 2)


def truncated_std_normal_moments(a, b):
    """Mean and variance of a standard normal truncated to [a, b] (either bound may be infinite).

    Closed form, written so that it stays accurate in the tails, where the textbook expressions
    (Simon, 2010) return negative variances or inf/nan: the interval is mirrored so that |a| <= |b|; an
    interval in the upper tail (0 <= a) uses the scaled complementary error function erfcx, and an
    interval containing 0 uses erf. Against a 60-digit reference, the relative error is below 1e-13 for
    the mean and 1e-5 for the variance, more accurate than ``scipy.stats.truncnorm`` and ~300x faster."""
    a, b = float(a), float(b)
    if b - a < 1e-3:
        # (almost) degenerate interval: the truncated normal is ~uniform on [a, b]
        return (a + b) / 2, (b - a) ** 2 / 12
    if abs(a) > abs(b):                    # mirror: the mean changes sign, the variance does not
        mean, var = truncated_std_normal_moments(-b, -a)
        return -mean, var
    if a >= 0:
        # 0 <= a < b: Z = Q(a) - Q(b) with Q(x) = exp(-x^2/2) erfcx(x/sqrt(2)) / 2; the common factor
        # exp(-a^2/2) cancels, and r = exp(-(b^2 - a^2)/2) is the ratio of the densities at b and a
        erfcx_a = float(sc.erfcx(a / _SQRT2))
        if math.isinf(b):
            r = erfcx_b = b_r = 0.0
        else:
            r = math.exp(-(b - a) * (b + a) / 2)
            erfcx_b = float(sc.erfcx(b / _SQRT2))
            b_r = b * r
        z = erfcx_a - r * erfcx_b
        mean = _SQRT_2_OVER_PI * (1.0 - r) / z
        second = 1.0 + _SQRT_2_OVER_PI * (a - b_r) / z
    else:
        # a < 0 <= b: the interval contains the mode, Z = (erf(b/sqrt(2)) - erf(a/sqrt(2))) / 2
        z = math.erf(b / _SQRT2) - math.erf(a / _SQRT2)
        mean = _SQRT_2_OVER_PI * (_exp_half_sq(a) - _exp_half_sq(b)) / z
        second = 1.0 + _SQRT_2_OVER_PI * (_x_exp_half_sq(a) - _x_exp_half_sq(b)) / z
    return mean, max(second - mean * mean, 0.0)
