"""The estimate every LM test carries: one step from the fit toward the alternative."""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from neighbayes import dgp
from neighbayes.diagnostics.lmtests._gaussian import orthogonal_lm
from neighbayes.diagnostics.lmtests.cross_sectional_glm import (
    bayesian_glm_lm_sarma_test,
    bayesian_glm_robust_lm_error_test,
    bayesian_glm_robust_lm_lag_test,
)
from neighbayes.models import OLS, SAR, SDEM, SDM, SEM, SLX, Logit, NegBin, Probit
from neighbayes.models.flow import OLSFlow

T = 3


def _model(cls, panel=False, **design):
    """An unfitted model of ``cls`` with a draw or two near its least-squares fit."""
    rng = np.random.default_rng(1)
    W = dgp.simulate_sar(n_side=6, seed=0)["W_sparse"]
    n, periods = W.shape[0], T if panel else 1
    X = np.column_stack([np.ones(n * periods), rng.standard_normal((n * periods, 2))])
    y = X @ [1.0, 0.6, -0.4] + rng.standard_normal(n * periods)
    if cls in (Logit, Probit):
        y = (y > 1.0).astype(float)
    elif cls is NegBin:
        y = rng.poisson(np.exp(0.3 * y)).astype(float)
    size = {"N": n, "T": periods} if panel else {}
    model = cls(y=y, X=X, W=W, **size, **design)
    k = model._X.shape[1] + (model._WX.shape[1] if model._has_wx_in_beta else 0)
    beta = 0.2 + 0.05 * rng.standard_normal((1, 50, k))
    noise = 0.02 * rng.standard_normal((4, 1, 50))
    post = {"beta": beta}
    if cls is NegBin:
        post["alpha"] = 2.0 + noise[0]
    elif cls not in (Logit, Probit):
        post["sigma"] = 1.0 + noise[0]
    if cls in (SAR, SDM):
        post["rho"] = 0.3 + noise[1]
    if cls in (SEM, SDEM):
        post["lam"] = 0.3 + noise[2]
    if design.get("unit_effects") == "random":
        post["unit_effect_sd"] = 0.5 + noise[3]
    model._idata = az.from_dict({"posterior": post})
    return model


def _flow():
    d = dgp.simulate_sar_flow(n=9, seed=0, distribution="normal")
    model = OLSFlow(d["y_vec"], d["X"], d["G"], col_names=d["col_names"])
    beta = np.linalg.lstsq(model._X, model._y, rcond=None)[0]
    post = {"beta": beta[None, None], "sigma": np.ones((1, 1))}
    model._idata = az.from_dict({"posterior": post})
    return model


CASES = {
    **{cls.__name__: (cls,) for cls in (OLS, SAR, SEM, SLX, SDM, SDEM)},
    **{cls.__name__: (cls,) for cls in (Logit, Probit, NegBin)},
    **{f"{cls.__name__}-FE": (cls, True, "fixed") for cls in (OLS, SAR, SEM, SDM)},
    **{f"{cls.__name__}-RE": (cls, True, "random") for cls in (OLS, SAR, SEM)},
}


@pytest.mark.parametrize("case", [*CASES, "OLSFlow"])
def test_the_statistic_is_the_estimates_squared_distance_from_zero(case):
    if case == "OLSFlow":
        model = _flow()
    else:
        cls, *design = CASES[case]
        panel = {"panel": True, "unit_effects": design[1]} if design else {}
        model = _model(cls, **panel)
    table = model.spatial_diagnostics()
    results = table.attrs["_raw_results"]
    assert list(results) == list(table.index)
    for label, r in results.items():
        assert len(r.coefs) == len(r.estimate) == len(r.estimate_sd), label
        if r.df < len(r.coefs):  # not every coefficient is identified
            assert np.isnan(r.estimate).all(), label
            continue
        distance = r.estimate @ np.linalg.solve(r.estimate_cov, r.estimate)
        assert distance == pytest.approx(r.statistic, rel=1e-8), label
        if r.df == 1:
            row = table.loc[label]
            assert row.estimate == r.estimate[0] and row.estimate_sd == r.estimate_sd[0]


def test_the_robust_pair_is_one_step_toward_the_model_with_both():
    model = _model(OLS)
    both = orthogonal_lm(model, ("rho", "lam"), test_type="both")
    pair = [
        orthogonal_lm(model, (a,), (b,), test_type=a)
        for a, b in (("rho", "lam"), ("lam", "rho"))
    ]
    assert both.coefs == ("rho", "lam")
    np.testing.assert_allclose([r.estimate[0] for r in pair], both.estimate)
    np.testing.assert_allclose([r.estimate_sd[0] for r in pair], both.estimate_sd)

    logit = _model(Logit)
    both = bayesian_glm_lm_sarma_test(logit)
    pair = [
        f(logit)
        for f in (bayesian_glm_robust_lm_lag_test, bayesian_glm_robust_lm_error_test)
    ]
    np.testing.assert_allclose([r.estimate[0] for r in pair], both.estimate)
    np.testing.assert_allclose([r.estimate_sd[0] for r in pair], both.estimate_sd)


def test_a_wx_estimate_is_the_slx_fit():
    """The SLX is linear in ``WX``, so the first step from OLS reaches it."""
    model = _model(OLS)
    X, WX, y = model._X, model._WX, model._y
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    post = {"beta": beta[None, None], "sigma": np.ones((1, 1))}
    model._idata = az.from_dict({"posterior": post})
    result = model.spatial_diagnostics().attrs["_raw_results"]["LM-WX"]
    slx = np.linalg.lstsq(np.hstack([X, WX]), y, rcond=None)[0]
    np.testing.assert_allclose(result.estimate, slx[X.shape[1] :])
    assert result.coefs == tuple(f"W*{x}" for x in model._wx_feature_names)


@pytest.mark.parametrize("cls", [OLS, SEM, Logit])
def test_a_wx_size_is_the_rho_that_moves_the_mean_as_much(cls):
    model = _model(cls)
    results = model.spatial_diagnostics().attrs["_raw_results"]
    mean = model._idata.posterior["beta"].mean(("chain", "draw")).values
    WXb = np.asarray(model._W_sparse @ (model._X @ mean))
    wx = results["LM-WX"]
    np.testing.assert_allclose(
        wx.size, wx.estimate * model._WX.std(axis=0) / WXb.std(), rtol=1e-6
    )
    np.testing.assert_allclose(wx.size_sd / wx.estimate_sd, wx.size / wx.estimate)
    lag = results["LM-Lag"]
    np.testing.assert_array_equal(lag.size, lag.estimate)
