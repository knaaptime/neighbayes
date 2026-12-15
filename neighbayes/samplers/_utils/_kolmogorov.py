r"""The Kolmogorov scale of the logistic, drawn on the host with numba.

A standard logistic :math:`\varepsilon` is a normal scale mixture,
:math:`\varepsilon \mid \lambda \sim N(0, \lambda^2)` with :math:`\lambda = 2K`
and :math:`K` Kolmogorov distributed (Stefanski 1991; Holmes & Held 2006).
Given an observed :math:`\varepsilon = u`, the variance :math:`v = \lambda^2`
has the density

.. math::
    p(v \mid u) \propto v^{-1/2} e^{-u^2 / (2v)} f(v), \qquad
    f(v) = \sum_{j \ge 1} (-1)^{j+1} j^2 e^{-j^2 v / 2},

:math:`f` the density of :math:`(2K)^2`.  With :math:`f(v) = e^{-v/2} S(v)`,
the proposal :math:`v^{-1/2} e^{-u^2/(2v) - v/2}` is the reciprocal of an
inverse Gaussian :math:`IG(1/|u|, 1)`, and :math:`S(v) \le 1` is the acceptance
probability, so the rejection sampler is exact.  :math:`S(v)` is decided
lazily by the squeeze of an alternating series: the :math:`j`-series above
:math:`v = 4/3`, and below it the Jacobi-transformed series

.. math::
    S(v) = \sqrt 2 \, \pi^{5/2} v^{-5/2} e^{v/2 - \pi^2/(2v)}
    \sum_{m \text{ odd}} (m^2 - v/\pi^2) e^{-(m^2 - 1)\pi^2/(2v)},

whose partial sums interleave around :math:`S(v)` when split term by term.
Below :math:`|u| = 10^{-4}` the proposal is :math:`\chi^2_1` and
:math:`e^{-u^2/(2v)}` joins the acceptance.

The algorithm is augax's ``sample_ks_scale``, line for line; this one runs on
the chain's NumPy ``Generator``, so the NumPy backend needs neither augax nor
JAX.
"""

from __future__ import annotations

import numba
import numpy as np

_PI2 = np.pi * np.pi
_KS_SPLIT = 4.0 / 3.0
_KS_LOG_LEFT = 0.5 * np.log(2.0) + 2.5 * np.log(np.pi)
# Below this |u| the proposal is chi^2_1; past _KS_HUGE_U, v is |u| to double
# precision.
_KS_SMALL_U = 1e-4
_KS_HUGE_U = 1e100


@numba.njit(cache=True, error_model="numpy")
def _inverse_gaussian_ratio(mu, rng):
    """``IG(mu, 1) / mu`` (Michael, Schucany & Haas 1976), stable for large ``mu``."""
    y = rng.standard_normal()
    v = mu * y * y
    w = 2.0 / (2.0 + v + np.sqrt(v) * np.sqrt(v + 4.0))
    if rng.random() * (1.0 + w) <= 1.0:
        return w
    return 1.0 / w


@numba.njit(cache=True, error_model="numpy")
def _ks_accept(v, U):
    """Whether ``U ~ U(0, 1)`` accepts ``v``: ``U < S(v)``, by the series' squeeze."""
    if v > _KS_SPLIT:
        X = np.exp(-0.5 * v)
        Z = 1.0
        j = 1
        while True:
            a = float((j + 1) * (j + 1))
            Z -= a * X ** (a - 1.0)
            if Z > U:
                return True
            b = float((j + 2) * (j + 2))
            tb = b * X ** (b - 1.0)
            Z += tb
            if Z < U:
                return False
            if tb == 0.0:  # the series has converged
                return Z > U
            j += 2
    H = _KS_LOG_LEFT - 2.5 * np.log(v) - _PI2 / (2.0 * v) + 0.5 * v
    lU = np.log(U)
    X = np.exp(-_PI2 / (2.0 * v))
    K = v / _PI2
    Z = 1.0
    m = 1
    while True:
        Z -= K * X ** float(m * m - 1)
        if H + np.log(Z) > lU:
            return True
        b = float((m + 2) * (m + 2))
        tb = b * X ** (b - 1.0)
        Z += tb
        if H + np.log(Z) < lU:
            return False
        if tb == 0.0:  # the series has converged
            return H + np.log(Z) > lU
        m += 2


@numba.njit(cache=True, error_model="numpy")
def _ks_scale(u, rng):
    """One draw of the scale ``lambda = sqrt(v)`` given ``eps = u``."""
    r = abs(u)
    if np.isnan(r):
        return np.nan
    if r > _KS_HUGE_U:
        return np.sqrt(r)
    while True:
        if r < _KS_SMALL_U:
            y = rng.standard_normal()
            v = y * y
            if rng.random() > np.exp(-0.5 * r * r / v):
                continue
        else:
            # 1 / v ~ IG(1 / |u|, 1)
            v = r / _inverse_gaussian_ratio(1.0 / r, rng)
        if _ks_accept(v, rng.random()):
            return np.sqrt(v)


@numba.njit(cache=True, error_model="numpy")
def _ks_scales(u, rng):
    out = np.empty(u.size)
    for i in range(u.size):
        out[i] = _ks_scale(u[i], rng)
    return out


def ks_scale_sample(u, rng: np.random.Generator) -> np.ndarray:
    """Draw each logistic disturbance's Kolmogorov scale given its value.

    Parameters
    ----------
    u : array_like
        The disturbances :math:`\\varepsilon`.
    rng : numpy.random.Generator
        The chain's generator; the draws advance its state.

    Returns
    -------
    numpy.ndarray
        The scales :math:`\\lambda`, float64, shaped as ``u``, with
        :math:`\\varepsilon \\mid \\lambda \\sim N(0, \\lambda^2)`.  A NaN
        disturbance draws NaN.
    """
    u = np.asarray(u, dtype=np.float64)
    return _ks_scales(np.ascontiguousarray(u).reshape(-1), rng).reshape(u.shape)
