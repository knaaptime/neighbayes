r"""Bayesian LM tests for the logit, probit and NB families (cross-section).

The tests follow the Bayesian LM template of the Gaussian suites: posterior
draws from the restricted model, the score of the alternative at each draw,
and the information at the posterior mean of the parameters.  The family
quantities (score residual ``e``, Fisher weight ``omega``, predicted
disturbance ``h``, ``tau = Var(h)``, ``kappa = Cov(e, h)``) are defined in
:mod:`._glm`.

At the GLM null (:class:`~neighbayes.models.Logit`,
:class:`~neighbayes.models.Probit`, :class:`~neighbayes.models.NegBin`) the
score of the latent SAR,
:math:`\eta = S(\rho)(X\beta + \varepsilon)` with :math:`\varepsilon` the
family's own disturbance, splits into a spillover and an error term,

.. math::
    s = e^\top W X\beta, \qquad q = e^\top W h,

uncorrelated with each other and with the scores of :math:`\beta` (and the
NB dispersion).  Each has its own information,

.. math::
    I_s = a^\top\Omega a - a^\top\Omega X (X^\top\Omega X)^{-1} X^\top\Omega a,
    \quad a = WX\beta, \qquad
    V_q = \sum_{i \ne j} w_{ij}^2\,\omega_i\tau_j + w_{ij}w_{ji}\,\kappa_i\kappa_j,

and the tests are

==================  ===========================================================  =====
label               statistic                                                    df
==================  ===========================================================  =====
LM-Lag              :math:`(s + q)^2/(I_s + V_q)`, the latent SAR's score test    1
LM-Error            :math:`q^2/V_q`, the latent SEM's score test                  1
Robust-LM-Lag       :math:`s^2/I_s`, the spillover alone                          1
Robust-LM-Error     :math:`(I_s q - V_q s)^2 / ((I_s + V_q) I_s V_q)`             1
LM-SARMA            :math:`s^2/I_s + q^2/V_q`                                     2
==================  ===========================================================  =====

In the Gaussian family the five are Anselin's LM-lag, LM-error, the robust
pair and the SARMA test; ``LM-Lag + Robust-LM-Error = LM-SARMA``.

The scores are evaluated at every posterior draw, where the score of
:math:`\beta`, :math:`X^\top e`, is not zero as it is at the restricted
maximum.  A score correlated with it then carries the posterior spread of
:math:`\beta`, which the partialled information leaves out: :math:`s` does,
through the part of :math:`WX\beta` in the span of :math:`X` (the intercept's
:math:`\beta_0 W\mathbf 1`, for a row-standardized :math:`W`).  Each such score
is therefore the Neyman-orthogonal one (Doğan, Taşpınar and Bera 2021),
:math:`s - J_{s\beta}J_{\beta\beta}^{-1}X^\top e` with the information at the
posterior mean, which equals :math:`s` at the maximum and is insensitive to
:math:`\beta` to first order.  :math:`q` needs no adjustment: its cross
information with :math:`\beta` and the NB dispersion is zero.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ._glm import (
    _weighted_mx_cross,
    _weighted_mx_quadratic,
    _weighted_T_ww,
    glm_family,
    glm_working_response,
    information_units,
    nb_dispersion_draws,
    score_units,
)
from .core import (
    BayesianLMTestResult,
    _finalize_lm,
    _get_posterior_draws,
    _lm_scalar,
    _lm_vector,
)


def _require_aspatial_fit(model, test_name: str):
    """Raise unless ``model`` has weights and its posterior no spatial parameter."""
    if getattr(model, "_W_sparse", None) is None:
        raise ValueError(
            f"{test_name} requires the model to have been constructed with a "
            "spatial weights matrix W."
        )
    if {"rho", "lam"} & set(model.inference_data.posterior.data_vars):
        raise ValueError(
            f"{test_name} tests an aspatial fit, and {type(model).__name__} has "
            "a spatial parameter."
        )


@dataclass
class _Scores:
    """Per-draw scores and posterior-mean information of one restricted fit.

    The score arrays carry one row per draw and a last row at the
    posterior-mean parameters, at which each statistic is evaluated.
    """

    family: str
    e: np.ndarray  # (draws, n) score residuals
    g_beta: np.ndarray  # (draws, k) the score of beta
    s: np.ndarray  # (draws,) spillover scores
    I_s: float
    q: np.ndarray  # (draws,) error scores e'Wh
    V_q: float
    omega: np.ndarray  # (n,) Fisher weights at the posterior mean


# The scores of one fit serve every test in its suite.
_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _error_variance(W, omega, tau, kappa) -> float:
    """``V_q``: the null variance of ``e'Wh`` for independent units."""
    W = sp.csr_matrix(W)
    return float(omega @ (W.multiply(W) @ tau) + kappa @ (W.multiply(W.T) @ kappa))


def _orthogonal(g, g_beta, B, U, omega):
    """The Neyman-orthogonal score ``g - J_{g beta} J_{beta beta}^{-1} g_beta``.

    ``B`` is the derivative of the linear predictor in ``beta`` and ``U`` in
    the tested parameters, both at the posterior mean; the information is
    their ``omega``-weighted cross products.
    """
    J_bb = B.T @ (omega[:, None] * B)
    J_bu = B.T @ (omega[:, None] * U) if U.ndim == 2 else B.T @ (omega * U)
    return g - g_beta @ np.linalg.solve(J_bb, J_bu)


def _scores(model, test_name: str) -> _Scores:
    """Score quantities of the aspatial fit, computed once per posterior."""
    _require_aspatial_fit(model, test_name)
    idata = model.inference_data
    cached = _CACHE.get(model)
    if cached is not None and cached[0] is idata:
        return cached[1]

    family = glm_family(model)
    y = np.asarray(model._y, dtype=np.float64)
    X = np.asarray(model._X, dtype=np.float64)
    W = sp.csr_matrix(model._W_sparse)
    beta = _get_posterior_draws(idata, "beta")
    r = r_bar = None
    if family == "negbin":
        r_draws = nb_dispersion_draws(model, idata, beta.shape[0])
        r_bar = float(r_draws.mean())
        r = np.r_[r_draws, r_bar][:, None]
    beta_bar = beta.mean(axis=0)
    beta = np.vstack([beta, beta_bar])
    eta, eta_bar = beta @ X.T, X @ beta_bar

    # A count's offset enters its mean, not the systematic part whose lag the
    # scores' directions (W X beta) differentiate.
    off = getattr(model, "_offset", None)
    log_mean, log_mean_bar = (
        (eta, eta_bar) if off is None else (eta + off, eta_bar + off)
    )
    e, h = score_units(family, y, log_mean, r)
    omega, tau, kappa = information_units(family, log_mean_bar, r_bar)
    g_beta, a, a_bar = e @ X, (W @ eta.T).T, W @ eta_bar  # a: W X beta per draw
    out = _Scores(
        family=family,
        e=e,
        g_beta=g_beta,
        s=_orthogonal(np.einsum("di,di->d", e, a), g_beta, X, a_bar, omega),
        I_s=_weighted_mx_quadratic(X, a_bar, omega),
        q=np.einsum("di,di->d", e, (W @ h.T).T),
        V_q=_error_variance(W, omega, tau, kappa),
        omega=omega,
    )
    _CACHE[model] = (idata, out)
    return out


def _details(model, sc: _Scores, **extra) -> dict:
    return {
        "model_type": getattr(model, "_model_type", None),
        "family": sc.family,
        **extra,
    }


def bayesian_glm_lm_lag_test(model) -> BayesianLMTestResult:
    r"""LM test for the latent SAR at the GLM null.

    :math:`(s + q)^2 / (I_s + V_q)`, the score test of
    :math:`\eta = S(\rho)(X\beta + \varepsilon)` against the logit or NB fit:
    the spillover and the error terms together, in the proportion one
    :math:`\rho` implies (see the module).

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = 1``.
    """
    sc = _scores(model, "bayesian_glm_lm_lag_test")
    score = sc.s + sc.q
    return _lm_scalar(
        score[:-1],
        sc.I_s + sc.V_q,
        test_type="bayesian_glm_lm_lag",
        df=1,
        details=_details(model, sc, s_mean=float(sc.s[-1]), q_mean=float(sc.q[-1])),
        score_bar=score[-1],
    )


def bayesian_glm_lm_error_test(model) -> BayesianLMTestResult:
    r"""LM test for a latent error process.

    :math:`q^2 / V_q` with :math:`q = e^\top W h`, the score test of the latent
    SEM, :math:`\eta = X\beta + S(\lambda)\varepsilon`.

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = 1``.
    """
    sc = _scores(model, "bayesian_glm_lm_error_test")
    return _lm_scalar(
        sc.q[:-1],
        sc.V_q,
        test_type="bayesian_glm_lm_error",
        df=1,
        details=_details(model, sc, q_mean=float(sc.q[-1])),
        score_bar=sc.q[-1],
    )


def bayesian_glm_robust_lm_lag_test(model) -> BayesianLMTestResult:
    r"""Robust LM test for the spillover at the GLM null.

    :math:`s^2 / I_s` with :math:`s = e^\top WX\beta`: the score of
    :math:`\eta = S(\rho)X\beta`, whose multiplier propagates the covariates
    only, and the Bera–Yoon robust lag test of the latent SAR, :math:`s` being
    uncorrelated with the error score.

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = 1``.
    """
    sc = _scores(model, "bayesian_glm_robust_lm_lag_test")
    return _lm_scalar(
        sc.s[:-1],
        sc.I_s,
        test_type="bayesian_glm_robust_lm_lag",
        df=1,
        details=_details(model, sc, s_mean=float(sc.s[-1])),
        score_bar=sc.s[-1],
    )


def bayesian_glm_robust_lm_error_test(model) -> BayesianLMTestResult:
    r"""Robust LM test for the error term at the GLM null.

    :math:`(I_s q - V_q s)^2 / ((I_s + V_q) I_s V_q)`: the error score purged
    of the spillover that one :math:`\rho` would carry with it, so that it
    detects error dependence the latent SAR does not explain.

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = 1``.
    """
    sc = _scores(model, "bayesian_glm_robust_lm_error_test")
    I_s, V_q = sc.I_s, sc.V_q
    norm = (I_s + V_q) * I_s * V_q + 1e-12
    LM = (I_s * sc.q - V_q * sc.s) ** 2 / norm
    return _finalize_lm(
        LM[:-1],
        test_type="bayesian_glm_robust_lm_error",
        df=1,
        details=_details(model, sc),
        statistic=LM[-1],
    )


def bayesian_glm_lm_sarma_test(model) -> BayesianLMTestResult:
    r"""Joint LM test for spillover and error at the GLM null.

    :math:`s^2/I_s + q^2/V_q`, the two uncorrelated scores together.

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = 2``.
    """
    sc = _scores(model, "bayesian_glm_lm_sarma_test")
    LM = sc.s**2 / (sc.I_s + 1e-12) + sc.q**2 / (sc.V_q + 1e-12)
    return _finalize_lm(
        LM[:-1],
        test_type="bayesian_glm_lm_sarma",
        df=2,
        details=_details(model, sc),
        statistic=LM[-1],
    )


def bayesian_glm_lm_wx_test(model) -> BayesianLMTestResult:
    r"""LM test for omitted :math:`WX` (H₀: θ = 0).

    The score is :math:`(WX)^\top e`, made Neyman-orthogonal to :math:`\beta`'s
    with its information partialled likewise (see the module), at the Fisher
    weights of the posterior mean.

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics, ``df = k_wx``.
    """
    _require_aspatial_fit(model, "bayesian_glm_lm_wx_test")
    WX = np.asarray(model._WX, dtype=np.float64)
    k_wx = WX.shape[1]
    if k_wx == 0:
        raise ValueError(
            "Model has no WX columns. The WX test requires at least one "
            "spatially lagged covariate (set ``durbin_vars`` at construction)."
        )
    sc = _scores(model, "bayesian_glm_lm_wx_test")
    X = np.asarray(model._X, dtype=np.float64)
    g = _orthogonal(sc.e @ WX, sc.g_beta, X, WX, sc.omega)
    V = _weighted_mx_cross(X, WX, WX, sc.omega)
    return _lm_vector(
        g[:-1],
        V,
        score_bar=g[-1],
        test_type="bayesian_glm_lm_wx",
        df=k_wx,
        details=_details(model, sc, k_wx=k_wx),
        label="V_theta_theta (GLM LM-WX)",
    )


def bayesian_glm_moran_working_test(model) -> BayesianLMTestResult:
    r"""Moran diagnostic on the working residuals at the GLM null.

    With :math:`\tilde e = \tilde z - X\beta` the working residual and
    :math:`\Omega` its weights (:mod:`._glm`: the PG mean weights of the logit
    and NB, the probit's Fisher weights),

    .. math::
        S^{(d)} = \tilde e^{(d)\top}\, \Omega^{(d)}\, W\, \tilde e^{(d)},
        \qquad
        V = \mathrm{tr}(W^2) + \sum_{i,j} \bar\omega_i/\bar\omega_j\, W_{ij}^2,

    the exact null variance of the statistic given the weights.  It pairs the
    score residual with the working residual, where the latent SEM's score
    pairs it with the predicted disturbance, so it is a residual diagnostic,
    not the score test of a fitted model (``LM-Error`` is that).

    Returns
    -------
    BayesianLMTestResult
        Per-draw samples, summary statistics, ``df = 1``.
    """
    _require_aspatial_fit(model, "bayesian_glm_moran_working_test")
    idata = model.inference_data
    beta_draws = _get_posterior_draws(idata, "beta")
    _, e_tilde, omega = glm_working_response(model, beta_draws, idata)
    W = model._W_sparse
    We = (W @ e_tilde.T).T
    S = np.einsum("di,di,di->d", e_tilde, omega, We)
    V = _weighted_T_ww(W, omega.mean(axis=0))
    return _lm_scalar(
        S,
        V,
        test_type="bayesian_glm_moran_working",
        df=1,
        details={"model_type": getattr(model, "_model_type", None)},
    )


__all__ = [
    "bayesian_glm_lm_lag_test",
    "bayesian_glm_lm_error_test",
    "bayesian_glm_robust_lm_lag_test",
    "bayesian_glm_robust_lm_error_test",
    "bayesian_glm_lm_sarma_test",
    "bayesian_glm_lm_wx_test",
    "bayesian_glm_moran_working_test",
]
