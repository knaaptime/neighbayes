"""Core helpers for Bayesian LM diagnostic tests.

This module contains the low-level building blocks shared across all
LM test families (cross-sectional, panel, flow):

- Posterior draw extraction
- Scalar / vector LM finalization
"""

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

from ..._lazy_deps import xr

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

#: Ridge added to the diagonal before inversion in :func:`_safe_inv`.
_INV_RIDGE = 1e-12

#: Condition-number threshold above which the regularized inverse falls back to ``pinv``.
_INV_COND_THRESHOLD = 1e12

# ---------------------------------------------------------------------------
# BayesianLMTestResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class BayesianLMTestResult:
    """Container for Bayesian LM test results.

    Attributes
    ----------
    lm_samples : np.ndarray
        The LM form of the score at each posterior draw.  These summarize the
        posterior, not the test.
    mean : float
        Mean of ``lm_samples``, the :math:`\\overline{\\mathrm{LM}}` of
        :cite:t:`knaap2026BayesianLagrangemultiplier`.
    median : float
        Median of ``lm_samples``.
    credible_interval : Tuple[float, float]
        2.5th and 97.5th percentiles of ``lm_samples``.
    bayes_pvalue : float
        ``1 - chi2.cdf(statistic, df)``; :math:`\\chi^2_{df}` under H₀
        (:cite:p:`dogan2021BayesianRobust`, Proposition 2).
        :cite:t:`knaap2026BayesianLagrangemultiplier` evaluates it at ``mean``.
    statistic : float
        The test statistic: the LM form of the posterior-mean score.  The
        posterior mean of the per-draw statistic exceeds it by the score's
        posterior variance in the metric of the information, which is not
        part of the test; ``mean`` keeps it, for the samples' summary.
    test_type : str
        Label identifying the test (e.g. ``"bayesian_lm_lag"``).
    df : int
        Degrees of freedom for the reference :math:`\\chi^2` distribution.
        Default is 1 for single-parameter tests.
    details : Dict[str, Any]
        Additional metadata (e.g. number of posterior draws).
    """

    lm_samples: np.ndarray
    mean: float
    median: float
    credible_interval: Tuple[float, float]
    bayes_pvalue: float
    test_type: str
    df: int = 1
    details: Dict[str, Any] = None
    statistic: float = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}
        if self.statistic is None:
            self.statistic = self.mean

    def to_dict(self):
        """Convert the test result to a dictionary."""
        d = {
            "lm_samples": self.lm_samples,
            "statistic": self.statistic,
            "mean": self.mean,
            "median": self.median,
            "credible_interval": self.credible_interval,
            "bayes_pvalue": self.bayes_pvalue,
            "test_type": self.test_type,
            "df": self.df,
        }
        if self.details:
            for k in self.details:
                d[k] = self.details[k]
        return d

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


def _finalize_lm(
    LM: np.ndarray,
    *,
    test_type: str,
    df: int,
    details: Optional[Dict[str, Any]] = None,
    statistic: Optional[float] = None,
) -> BayesianLMTestResult:
    """Build a :class:`BayesianLMTestResult` from per-draw LM samples.

    Centralizes the boilerplate (mean / median / 95% CI / Bayesian p-value
    against ``chi2(df)``) shared by every Bayesian LM test in this module.
    ``statistic`` is the LM form of the posterior-mean score, against which
    the p-value is computed; without it, the mean of the samples is used.
    The ``n_draws`` entry is added to ``details`` automatically.
    """
    LM = np.asarray(LM)
    mean = float(np.mean(LM))
    median = float(np.median(LM))
    ci = (float(np.percentile(LM, 2.5)), float(np.percentile(LM, 97.5)))
    statistic = mean if statistic is None else float(statistic)
    bayes_pvalue = float(1 - sp_stats.chi2.cdf(statistic, df))
    merged: Dict[str, Any] = {"n_draws": int(LM.shape[0])}
    if details:
        merged.update(details)
    return BayesianLMTestResult(
        lm_samples=LM,
        mean=mean,
        median=median,
        credible_interval=ci,
        bayes_pvalue=bayes_pvalue,
        test_type=test_type,
        df=df,
        details=merged,
        statistic=statistic,
    )


def _safe_inv(M: np.ndarray, label: str = "information matrix") -> np.ndarray:
    """Robust matrix inverse for LM-test information / cross-product matrices.

    Adds a tiny ridge (``_INV_RIDGE * I``) to prevent exact singularity, checks
    the condition number of the regularized matrix, and emits a
    ``RuntimeWarning`` plus falls back to ``np.linalg.pinv`` when
    ``cond > _INV_COND_THRESHOLD``.

    Parameters
    ----------
    M : np.ndarray
        Square matrix to invert (typically a Fisher information block or
        :math:`X^\\top X`).
    label : str
        Human-readable label used in the warning message.

    Returns
    -------
    np.ndarray
        Either ``inv(M + ε I)`` (well-conditioned) or ``pinv(M)``
        (ill-conditioned).
    """
    M = np.asarray(M, dtype=np.float64)
    n = M.shape[0]
    M_reg = M + _INV_RIDGE * np.eye(n)
    cond = np.linalg.cond(M_reg)
    if not np.isfinite(cond) or cond > _INV_COND_THRESHOLD:
        warnings.warn(
            f"{label} is ill-conditioned (cond={cond:.2e}); "
            f"ridge {_INV_RIDGE:.0e} insufficient, falling back to pseudo-inverse.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.linalg.pinv(M)
    return np.linalg.inv(M_reg)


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


# ---------------------------------------------------------------------------
# Phase-1 helpers — extracted from duplicated boilerplate across ~30 tests
# ---------------------------------------------------------------------------


def _lm_scalar(
    score: np.ndarray,
    variance: float,
    *,
    test_type: str,
    df: int,
    details: Optional[Dict[str, Any]] = None,
    score_bar: Optional[float] = None,
) -> BayesianLMTestResult:
    """Finalize a scalar LM statistic: ``LM = score² / variance``.

    Centralizes the ``1e-12`` epsilon guard and the call to
    :func:`_finalize_lm`.  The statistic is the LM form of ``score_bar``, the
    score at the posterior-mean parameters, or of the posterior-mean score.
    """
    LM = score**2 / (variance + 1e-12)
    g = float(np.mean(score)) if score_bar is None else float(score_bar)
    statistic = g**2 / (variance + 1e-12)
    return _finalize_lm(
        LM, test_type=test_type, df=df, details=details, statistic=statistic
    )


def _lm_vector(
    score: np.ndarray,
    V: np.ndarray,
    *,
    test_type: str,
    df: int,
    details: Optional[Dict[str, Any]] = None,
    label: str = "information matrix",
    score_bar: Optional[np.ndarray] = None,
) -> BayesianLMTestResult:
    """Finalize a vector LM statistic: ``LM = g' V⁻¹ g``.

    Centralizes the ``_safe_inv`` call, the ``einsum`` pattern, and the
    ``1e-12`` epsilon guard.  The statistic is the LM form of ``score_bar``
    (see :func:`_lm_scalar`).
    """
    V_inv = _safe_inv(V, label)
    LM = np.einsum("di,ij,dj->d", score, V_inv, score)
    g = np.mean(score, axis=0) if score_bar is None else np.asarray(score_bar)
    return _finalize_lm(
        LM, test_type=test_type, df=df, details=details, statistic=float(g @ V_inv @ g)
    )


# ---------------------------------------------------------------------------
# Shared utilities for information-matrix blocks and projections
# ---------------------------------------------------------------------------
