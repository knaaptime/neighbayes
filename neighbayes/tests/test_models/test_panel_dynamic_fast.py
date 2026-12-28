"""Fast tests for dynamic panel model methods without full MCMC."""

from __future__ import annotations

import arviz as az
import numpy as np
import pymc as pm
import pytest
import xarray as xr

from neighbayes.models import OLS, SAR, SDEM, SDM, SEM, SLX
from neighbayes.tests.helpers import W_to_graph, make_line_W


def _idata(vars_dict: dict[str, np.ndarray]) -> xr.DataTree:
    payload = {k: np.asarray(v)[None, ...] for k, v in vars_dict.items()}
    return az.from_dict({"posterior": payload})


def _panel_data(seed: int = 50):
    rng = np.random.default_rng(seed)
    N, T = 4, 3
    n = N * T
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    y = 0.2 + 0.9 * x1 + rng.normal(scale=0.25, size=n)
    W = W_to_graph(make_line_W(N))
    return y, X, W, N, T


def test_dynamic_panel_models_fitted_values_and_effects_with_mock_posteriors():
    y, X, W, N, T = _panel_data()

    # k=2, kw=1 => beta length is 3, and 2 for OLS, which has no WX
    beta = np.array([0.25, 0.85, 0.10])

    dlm = OLS(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    dlm._idata = _idata(
        {
            "beta": np.stack([beta[:2], beta[:2] + 1e-3]),
            "phi": np.array([0.4, 0.401]),
        }
    )

    sdmr = SDM(dynamic="restricted", y=y, X=X, W=W, N=N, T=T)
    sdmr._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
            "rho": np.array([0.2, 0.201]),
        }
    )

    sdmu = SDM(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    sdmu._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
            "rho": np.array([0.2, 0.201]),
            "theta": np.array([-0.1, -0.099]),
        }
    )

    for model in [dlm, sdmr, sdmu]:
        fitted = model.fitted_values()
        effects = model.impacts()

        assert fitted.shape[0] == N * (T - 1)
        assert np.all(np.isfinite(fitted))
        assert set(effects.columns) == {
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
        assert np.all(np.isfinite(effects["direct"].values))


def test_dynamic_ols_has_no_wx():
    """``OLS(dynamic=True)`` once estimated ``W*x``, which is the dynamic SLX."""
    y, X, W, N, T = _panel_data(seed=51)
    model = OLS(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    assert list(model._build_pymc_model().coords["coefficient"]) == ["x0", "x1"]

    rng = np.random.default_rng(0)
    model._idata = _idata(
        {
            "beta": np.array([0.3, 0.8]) + 0.05 * rng.normal(size=(50, 2)),
            "phi": 0.4 + 0.05 * rng.normal(size=50),
            "sigma": 0.3 + 0.01 * rng.random(size=50),
        }
    )
    effects = model.impacts()
    assert list(effects.index) == ["x1"]
    assert np.allclose(effects["indirect"], 0.0)
    assert np.allclose(effects["direct"], effects["total"])

    # Every test of the suite applies, those for leaving WX out included.
    tests = model.spatial_diagnostics()
    assert "Panel-LM-WX" in tests.index
    assert np.all(np.isfinite(tests["statistic"]))


def test_dynamic_models_require_a_panel():
    """T=1 is a cross-section, so a dynamic model with one period is refused."""
    rng = np.random.default_rng(52)
    N, T = 4, 1
    y = rng.normal(size=N * T)
    X = np.column_stack([np.ones(N * T), rng.normal(size=N * T)])
    W = W_to_graph(make_line_W(N))

    with pytest.raises(ValueError, match="dynamic needs a panel"):
        OLS(dynamic=True, y=y, X=X, W=W, N=N, T=T)


def test_dynamic_sar_panel_fitted_values_and_effects():
    y, X, W, N, T = _panel_data()
    beta = np.array([0.25, 0.85])

    model = SAR(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    model._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
            "rho": np.array([0.2, 0.201]),
        }
    )

    fitted = model.fitted_values()
    effects = model.impacts()

    assert fitted.shape[0] == N * (T - 1)
    assert np.all(np.isfinite(fitted))
    assert set(effects.columns) == {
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
    assert np.all(np.isfinite(effects["direct"].values))
    # SAR has indirect effects via rho
    assert not np.allclose(effects["indirect"].values, 0.0)


def test_dynamic_sem_panel_fitted_values_and_effects():
    y, X, W, N, T = _panel_data()
    beta = np.array([0.25, 0.85])

    model = SEM(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    model._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
            "lam": np.array([0.2, 0.201]),
        }
    )

    fitted = model.fitted_values()
    effects = model.impacts()

    assert fitted.shape[0] == N * (T - 1)
    assert np.all(np.isfinite(fitted))
    # SEM has no indirect effects
    assert np.allclose(effects["indirect"].values, 0.0)


def test_dynamic_sdem_panel_fitted_values_and_effects():
    y, X, W, N, T = _panel_data()
    beta = np.array([0.25, 0.85, 0.10])  # k=2, kw=1

    model = SDEM(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    model._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
            "lam": np.array([0.2, 0.201]),
        }
    )

    fitted = model.fitted_values()
    effects = model.impacts()

    assert fitted.shape[0] == N * (T - 1)
    assert np.all(np.isfinite(fitted))
    # SDEM panel: effects DataFrame should have valid columns
    assert "direct" in effects.columns
    assert "indirect" in effects.columns
    assert "total" in effects.columns
    assert np.all(np.isfinite(effects["direct"].values))


@pytest.mark.parametrize(
    "cls, spatial, dynamic",
    [
        (OLS, (), True),
        (SAR, ("rho",), True),
        (SEM, ("lam",), True),
        (SLX, (), True),
        (SDM, ("rho", "theta"), True),
        (SDM, ("rho",), "restricted"),
        (SDEM, ("lam",), True),
    ],
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_dynamic_residuals_start_at_the_second_period(cls, spatial, dynamic):
    y, X, W, N, T = _panel_data()
    model = cls(dynamic=dynamic, y=y, X=X, W=W, N=N, T=T)
    beta = np.array([0.25, 0.85, 0.10])[: len(model._beta_names())]
    draws = {"beta": np.stack([beta, beta]), "phi": np.array([0.4, 0.4])}
    model._idata = _idata(draws | {name: np.array([0.2, 0.2]) for name in spatial})

    residuals = model.residuals()
    assert residuals.shape == (N * (T - 1),)
    np.testing.assert_allclose(residuals + model.fitted_values(), y[N:])


def test_dynamic_slx_panel_fitted_values_and_effects():
    y, X, W, N, T = _panel_data()
    beta = np.array([0.25, 0.85, 0.10])  # k=2, kw=1

    model = SLX(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    model._idata = _idata(
        {
            "beta": np.stack([beta, beta + 1e-3]),
            "phi": np.array([0.4, 0.401]),
        }
    )

    fitted = model.fitted_values()
    effects = model.impacts()

    assert fitted.shape[0] == N * (T - 1)
    assert np.all(np.isfinite(fitted))
    assert set(effects.columns) == {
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


@pytest.mark.parametrize(
    "cls,expected_present,expected_absent",
    [
        (SAR, ("rho", "phi"), ()),
        (SEM, ("lam", "phi"), ()),
        (SDEM, ("lam", "phi"), ()),
        (SLX, ("phi",), ("rho", "lam")),
    ],
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_dynamic_panel_builds_pymc_model(cls, expected_present, expected_absent):
    y, X, W, N, T = _panel_data()
    model = cls(y=y, X=X, W=W, N=N, T=T, dynamic=True)
    pymc_model = model._build_pymc_model()
    rv_names = [v.name for v in pymc_model.free_RVs]
    for name in expected_present:
        assert name in rv_names
    for name in expected_absent:
        assert name not in rv_names


# ---------------------------------------------------------------------------
# Nickell bias guard: unit effects must raise ValueError for all dynamic models
# ---------------------------------------------------------------------------

_DYNAMIC_DESIGNS = [
    (OLS, True),
    (SDM, "restricted"),
    (SDM, True),
    (SAR, True),
    (SEM, True),
    (SDEM, True),
    (SLX, True),
]


@pytest.mark.parametrize(
    "unit,time", [("fixed", False), ("fixed", True), ("random", False)]
)
@pytest.mark.parametrize(
    "cls,dynamic", _DYNAMIC_DESIGNS, ids=lambda v: getattr(v, "__name__", str(v))
)
def test_dynamic_panel_unit_effects_raise_nickell_bias(cls, dynamic, unit, time):
    """Unit effects, alone or two-way, must raise for dynamic panel models.

    The within-transformation creates correlation between the demeaned
    lagged dependent variable and the demeaned error, biasing the
    autoregressive coefficient toward zero (Nickell, 1981).
    """
    y, X, W, N, T = _panel_data()
    with pytest.raises(ValueError, match="Nickell"):
        cls(
            y=y, X=X, W=W, N=N, T=T, dynamic=dynamic, unit_effects=unit,
            time_effects=time,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Build / branch coverage (formerly test_panel_dynamic_builds_fast.py)
# ---------------------------------------------------------------------------


def _builds_data(seed: int = 100):
    rng = np.random.default_rng(seed)
    N, T = 4, 4
    n = N * T
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    y = 0.3 + 0.7 * x1 + rng.normal(scale=0.2, size=n)
    W = W_to_graph(make_line_W(N))
    return y, X, W, N, T


def test_dynamic_panel_build_pymc_models_and_prepare_dynamic_design_cache():
    y, X, W, N, T = _builds_data()

    models = [
        OLS(dynamic=True, y=y, X=X, W=W, N=N, T=T),
        SDM(dynamic="restricted", y=y, X=X, W=W, N=N, T=T),
        SDM(dynamic=True, y=y, X=X, W=W, N=N, T=T),
    ]

    for model in models:
        pymc_model = model._build_pymc_model()
        assert isinstance(pymc_model, pm.Model)

        # Exercise the cached branch in _prepare_dynamic_design.
        z0 = model._Z_dyn
        model._prepare_dynamic_design()
        assert model._Z_dyn is z0


def test_dynamic_sdm_models_no_wx_branch_effects_and_names():
    y, _, W, N, T = _builds_data(seed=101)

    # Use X with 2 columns (intercept + x1) so WX has 1 column
    X = np.column_stack([np.ones(N * T), np.linspace(-1, 1, N * T)])

    sdmr = SDM(dynamic="restricted", y=y, X=X, W=W, N=N, T=T)
    sdmr._idata = _idata(
        {
            "beta": np.array([[0.2, 0.5, 0.1], [0.201, 0.501, 0.101]]),
            "phi": np.array([0.4, 0.401]),
            "rho": np.array([0.1, 0.101]),
        }
    )

    sdmu = SDM(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    sdmu._idata = _idata(
        {
            "beta": np.array([[0.2, 0.5, 0.1], [0.201, 0.501, 0.101]]),
            "phi": np.array([0.4, 0.401]),
            "rho": np.array([0.1, 0.101]),
            "theta": np.array([0.0, 0.001]),
        }
    )

    for model in [sdmr, sdmu]:
        eff = model.impacts()
        # SDM models with WX terms report effects for lagged covariates only
        assert len(eff.index) >= 1
        assert np.all(np.isfinite(eff["direct"].values))
        assert np.all(np.isfinite(eff["indirect"].values))
        assert np.all(np.isfinite(eff["total"].values))


def test_dynamic_beta_names_include_wx_labels_when_present():
    y, X, W, N, T = _builds_data(seed=102)

    model = SLX(dynamic=True, y=y, X=X, W=W, N=N, T=T)
    names = model._beta_names()

    assert any(name.startswith("W*") for name in names)
    assert len(names) > X.shape[1]
