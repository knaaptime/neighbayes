"""Core helpers for Bayesian LM diagnostic tests.

This module contains the low-level building blocks shared across all
LM test families (cross-sectional, panel, flow):

- Posterior draw extraction
- The test and its estimate from the efficient scores
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from ..._lazy_deps import xr

# ---------------------------------------------------------------------------
# BayesianLMTestResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class BayesianLMTestResult:
    r"""A Bayesian LM test, and the estimate of what it tests.

    Attributes
    ----------
    statistic : float
        The LM form :math:`g^\top V^{-1}g` of the score at the posterior-mean
        parameters.
    df : int
        Degrees of freedom of the reference :math:`\chi^2` distribution.
    bayes_pvalue : float
        ``1 - chi2.cdf(statistic, df)``; :math:`\chi^2_{df}` under H₀
        (:cite:p:`dogan2021BayesianRobust`, Proposition 2).
        :cite:t:`knaap2026BayesianLagrangemultiplier` evaluates it at ``mean``.
    coefs : tuple of str
        The coefficients tested, ``"rho"``, ``"lam"`` or a covariate's lag.
    estimate : np.ndarray
        The test's estimate of them, :math:`\tilde\psi = V^{-1}g`: one step
        from the fitted model toward the one that adds them.  The coefficients
        the test is robust to are free, any other the fit leaves out is zero.
        NaN where the data do not identify every coefficient tested.
    estimate_cov : np.ndarray
        Its covariance :math:`V^{-1}`.  The statistic is the estimate's squared
        distance from zero in it, :math:`\tilde\psi^\top V\tilde\psi`.
    size_scale : np.ndarray
        What puts each estimate on the scale of :math:`\rho`: 1 for
        :math:`\rho` and :math:`\lambda`, and
        :math:`\mathrm{sd}(WX_k)/\mathrm{sd}(WX\beta)` for a covariate's lag,
        whose ``size`` is then the :math:`\rho` that moves the mean as much.
    lm_samples : np.ndarray
        The LM form of the score at each posterior draw.  These summarize the
        posterior, not the test.
    mean : float
        Mean of ``lm_samples``, the :math:`\overline{\mathrm{LM}}` of
        :cite:t:`knaap2026BayesianLagrangemultiplier`.  It exceeds ``statistic``
        by the score's posterior variance in the metric of :math:`V`.
    median : float
        Median of ``lm_samples``.
    credible_interval : tuple of float
        2.5th and 97.5th percentiles of ``lm_samples``.
    test_type : str
        Label identifying the test (e.g. ``"bayesian_lm_lag"``).
    details : dict
        Additional metadata (e.g. number of posterior draws).
    """

    statistic: float
    df: int
    bayes_pvalue: float
    coefs: tuple[str, ...]
    estimate: np.ndarray
    estimate_cov: np.ndarray
    size_scale: np.ndarray
    lm_samples: np.ndarray
    test_type: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def estimate_sd(self) -> np.ndarray:
        """Standard deviations of ``estimate``."""
        return np.sqrt(np.diag(self.estimate_cov))

    @property
    def size(self) -> np.ndarray:
        """``estimate`` on the scale of :math:`\\rho`."""
        return self.estimate * self.size_scale

    @property
    def size_sd(self) -> np.ndarray:
        """Standard deviations of ``size``."""
        return self.estimate_sd * self.size_scale

    @property
    def mean(self) -> float:
        return float(np.mean(self.lm_samples))

    @property
    def median(self) -> float:
        return float(np.median(self.lm_samples))

    @property
    def credible_interval(self) -> tuple[float, float]:
        low, high = np.percentile(self.lm_samples, [2.5, 97.5])
        return float(low), float(high)

    def to_dict(self):
        """Convert the test result to a dictionary."""
        names = (
            "statistic", "df", "bayes_pvalue", "coefs", "estimate", "estimate_sd",
            "size", "size_sd", "lm_samples", "mean", "median", "credible_interval", "test_type",
        )  # fmt: skip
        return {name: getattr(self, name) for name in names} | self.details

    def to_series(self):
        """Convert the test result to a pandas Series."""
        import pandas as pd

        return pd.Series(self.to_dict())


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _get_posterior_draws(idata: xr.DataTree, param: str) -> np.ndarray:
    """Extract posterior draws for a parameter from an ArviZ DataTree object.

    Parameters
    ----------
    idata : xarray.DataTree
        DataTree object containing posterior samples.
    param : str
        Name of the parameter to extract.

    Returns
    -------
    np.ndarray
        Posterior draws, reshaped to (draws, ...) where draws is the total
        number of samples.
    """
    arr = idata.posterior[param]
    arr = arr.values if hasattr(arr, "values") else arr
    return arr.reshape(-1, *arr.shape[2:])


def _lm_result(
    g: np.ndarray,
    V: np.ndarray,
    coefs: tuple[str, ...],
    *,
    test_type: str,
    total: np.ndarray | None = None,
    size_scale: np.ndarray | None = None,
    details: dict[str, Any] | None = None,
) -> BayesianLMTestResult:
    """The test of the efficient scores ``g`` of ``coefs``, whose information is ``V``.

    ``g`` has a row per posterior draw and a last row at the posterior-mean
    parameters, where the statistic and the estimate are.  ``total`` is each
    coefficient's information before the scores were made orthogonal to anything,
    of which the data may leave none: ``df`` is the rank of ``V`` against it, and
    the test is NaN at rank zero.
    """
    q = len(coefs)
    g = np.asarray(g, dtype=np.float64).reshape(-1, q)
    V = np.asarray(V, dtype=np.float64).reshape(q, q)
    root = _inverse_root(V, total, tol=1e-8)
    df = root.shape[1]
    if df == 0:
        warnings.warn(
            f"{test_type}: the data cannot tell the tested direction from those "
            "the null estimates and the test is robust to.",
            RuntimeWarning,
            stacklevel=2,
        )
    LM = np.sum((g @ root) ** 2, axis=1) if df else np.full(len(g), np.nan)
    identified = df == q
    return BayesianLMTestResult(
        statistic=float(LM[-1]),
        df=df or q,
        bayes_pvalue=float(sp_stats.chi2.sf(LM[-1], df or q)),
        coefs=tuple(coefs),
        estimate=root @ (root.T @ g[-1]) if identified else np.full(q, np.nan),
        estimate_cov=root @ root.T if identified else np.full((q, q), np.nan),
        size_scale=np.ones(q) if size_scale is None else np.asarray(size_scale),
        lm_samples=LM[:-1],
        test_type=test_type,
        details={"n_draws": len(g) - 1, **(details or {})},
    )


def _wx_names(model) -> list[str]:
    """The names of the ``WX`` columns' coefficients."""
    k = model._WX.shape[1]
    names = getattr(model, "_wx_feature_names", ())
    return [f"W*{x}" for x in (names if len(names) == k else range(k))]


def _inverse_root(M: np.ndarray, total=None, tol: float = 1e-12) -> np.ndarray:
    """``R`` with ``R @ R.T`` the inverse of the information ``M``.

    A direction with less than ``tol`` of its own information left is dropped,
    so ``R`` has as many columns as ``M`` has rank.  ``total`` is each
    coefficient's information, the diagonal of ``M`` unless something has been
    projected out of it; measuring against it frees the rank from units.
    """
    total = np.diag(M) if total is None else np.asarray(total, dtype=np.float64)
    scale = np.zeros(len(total))
    np.divide(1.0, np.sqrt(total), out=scale, where=total > 0)
    size, axes = np.linalg.eigh(M * np.outer(scale, scale))
    known = size > tol
    return scale[:, None] * axes[:, known] / np.sqrt(size[known])


def _resolve_X_for_beta(model, beta_draws: np.ndarray) -> np.ndarray:
    """Return the design matrix matching the posterior beta dimensions.

    When Gibbs sampling drops the intercept column for FE models,
    ``beta_draws`` has fewer columns than ``model._X``.  This function
    auto-detects that case and returns the appropriate sub-matrix.

    For models with WX coefficients (SDM, SDEM, SLX), the design
    matrix is ``[X, WX]`` (or ``[X[:, ni], WX]`` when the intercept
    is dropped).
    """
    k_beta = beta_draws.shape[1]
    ni = model._nonintercept_indices
    intercept_dropped = len(ni) < model._X.shape[1] and k_beta < model._X.shape[1]

    if intercept_dropped:
        X_base = model._X[:, ni]
    else:
        X_base = model._X

    # Check whether beta covers both X and WX blocks
    if (
        hasattr(model, "_WX")
        and model._WX.shape[1] > 0
        and k_beta == X_base.shape[1] + model._WX.shape[1]
    ):
        return np.hstack([X_base, model._WX])

    # Beta covers only the X block (or X_base already matches)
    if k_beta == X_base.shape[1]:
        return X_base

    # Fallback: try full X with WX
    if (
        hasattr(model, "_WX")
        and model._WX.shape[1] > 0
        and k_beta == model._X.shape[1] + model._WX.shape[1]
    ):
        return np.hstack([model._X, model._WX])

    return model._X
