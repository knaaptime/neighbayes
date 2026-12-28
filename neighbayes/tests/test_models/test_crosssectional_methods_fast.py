"""Fast method/build tests for cross-sectional spatial models (SLX/SEM/SDEM/SDM).

These tests inject a mock posterior into ``model._idata`` to exercise
``fitted_values``, ``impacts``, ``_beta_names``, and ``_build_pymc_model``
without running MCMC.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from neighbayes.models import SAR, SDEM, SDM, SEM, SLX
from neighbayes.tests.helpers import W_to_graph, make_line_W

_EXPECTED_EFFECT_COLUMNS = {
    "direct",
    "direct_ci_lower",
    "direct_ci_upper",
    "direct_pvalue",
    "indirect",
    "indirect_ci_lower",
    "indirect_ci_upper",
    "indirect_pvalue",
    "total",
    "total_ci_lower",
    "total_ci_upper",
    "total_pvalue",
}


def _idata(vars_dict: dict[str, np.ndarray]) -> xr.DataTree:
    payload = {k: np.asarray(v)[None, ...] for k, v in vars_dict.items()}
    return az.from_dict({"posterior": payload})


def test_sar_nuts_logp_and_gradient_are_finite():
    """The SAR NUTS model's log density and gradient compile and evaluate.

    With the pointwise log-likelihood requested, the likelihood is a custom
    density carrying the Jacobian per observation.
    """
    y, X, W = _cs_data()
    model = SAR(y=y, X=X, W=W)._build_pymc_model(compute_log_likelihood=True)
    point = model.initial_point()
    assert np.isfinite(model.compile_logp()(point))
    assert np.all(np.isfinite(model.compile_dlogp()(point)))


def _cs_data(seed: int = 90, *, intercept: bool = True):
    rng = np.random.default_rng(seed)
    n = 8
    x1 = rng.normal(size=n)
    if intercept:
        X = np.column_stack([np.ones(n), x1])
        y = 0.5 + 0.9 * x1 + rng.normal(scale=0.3, size=n)
    else:
        x2 = rng.normal(size=n)
        X = np.column_stack([x1, x2])
        y = 0.8 * x1 - 0.3 * x2 + rng.normal(scale=0.3, size=n)
    W = W_to_graph(make_line_W(n))
    return y, X, W


@pytest.mark.parametrize("model_cls", [SLX, SDEM, SDM])
def test_beta_names_include_spatially_lagged_labels(model_cls):
    y, X, W = _cs_data(seed=92)
    model = model_cls(y=y, X=X, W=W)
    names = model._beta_names()
    assert len(names) > X.shape[1]
    assert any(name.startswith("W*") for name in names)


@pytest.mark.parametrize("case", ["intercept", "no intercept", "one lagged covariate"])
def test_slx_fitted_values_residuals_and_effects_with_mock_posterior(case):
    """WX has a column per lagged covariate, which is fewer than X when an
    intercept or ``durbin_vars`` leaves some unlagged."""
    y, X, W = _cs_data(seed=111, intercept=case == "intercept")
    if case == "no intercept":
        data = pd.DataFrame(X, columns=["x0", "x1"]).assign(y=y)
        model = SLX(formula="y ~ 0 + x0 + x1", data=data, W=W)
    else:
        durbin_vars = ["x0"] if case == "one lagged covariate" else None
        model = SLX(y=y, X=X, W=W, durbin_vars=durbin_vars)

    X = model._X
    k, k_wx = X.shape[1], model._WX.shape[1]
    assert k_wx == (2 if case == "no intercept" else 1)
    beta = np.linspace(0.3, 0.6, k + k_wx)
    model._idata = _idata({"beta": np.stack([beta, beta])})

    expected = X @ beta[:k] + model._WX @ beta[k:]
    np.testing.assert_allclose(model.fitted_values(), expected)
    np.testing.assert_allclose(model.residuals(), y - expected)
    effects = model.impacts()
    assert set(effects.columns) == _EXPECTED_EFFECT_COLUMNS
    assert np.all(np.isfinite(effects["direct"].values))


def test_sem_sdem_sdm_fitted_values_and_effects_with_mock_posteriors():
    y, X, W = _cs_data(seed=91)

    sem = SEM(y=y, X=X, W=W)
    sem._idata = _idata(
        {
            "beta": np.stack([np.array([0.3, 0.8]), np.array([0.301, 0.801])]),
            "lam": np.array([0.1, 0.101]),
        }
    )

    # k=2, kw=1 -> beta length 3 for SDEM/SDM
    beta3 = np.array([0.3, 0.8, 0.15])

    sdem = SDEM(y=y, X=X, W=W)
    sdem._idata = _idata(
        {
            "beta": np.stack([beta3, beta3 + 1e-3]),
            "lam": np.array([0.1, 0.101]),
        }
    )

    sdm = SDM(y=y, X=X, W=W)
    sdm._idata = _idata(
        {
            "beta": np.stack([beta3, beta3 + 1e-3]),
            "rho": np.array([0.2, 0.201]),
        }
    )

    for model in [sem, sdem, sdm]:
        fitted = model.fitted_values()
        effects = model.impacts()
        assert fitted.shape == y.shape
        assert np.all(np.isfinite(fitted))
        assert set(effects.columns) == _EXPECTED_EFFECT_COLUMNS
        assert np.all(np.isfinite(effects["direct"].values))

    sem_eff = sem.impacts()
    assert np.allclose(sem_eff["indirect"].values, 0.0)
