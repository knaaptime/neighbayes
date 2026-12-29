"""Unit effects of the static Gaussian panels: random, spatial and double.

The six processes share one implementation (:mod:`neighbayes.models.panel._re`)
and one sampler (:mod:`neighbayes.samplers.panel`).  The design tests read the
matrices, the sampler tests compare its draws with the exact posterior, and the
two backends and :class:`~neighbayes.models.Multilevel` with each other.
"""

from __future__ import annotations

import importlib.util

import arviz as az
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.special import logsumexp

from neighbayes.diagnostics._native_log_posterior import native_log_posterior
from neighbayes.models import OLS, SAR, SDEM, SDM, SEM, SLX, Level, Multilevel
from neighbayes.tests.helpers import assert_same_posterior, make_rook_W

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="JAX not installed"
)
BACKENDS = ["numpy", pytest.param("jax", marks=requires_jax)]
MODELS = [OLS, SLX, SAR, SEM, SDM, SDEM]


def _panel(side=6, T=4, seed=0, rho=0.4, lam_effect=0.5):
    """A SAR panel whose effects follow the units' means of ``x1`` and a SAR."""
    rng = np.random.default_rng(seed)
    W = make_rook_W(side)
    W = W / W.sum(axis=1, keepdims=True)
    N = side**2
    x1 = rng.normal(size=(T, N)) + rng.normal(size=N)
    x2 = rng.normal(size=(T, N))
    effects = np.linalg.solve(np.eye(N) - lam_effect * W, rng.normal(size=N))
    index = 1.0 + x1 - 0.5 * x2 + x1.mean(axis=0) + effects
    y = np.linalg.solve(np.eye(N) - rho * W, (index + rng.normal(size=(T, N))).T).T
    df = pd.DataFrame(
        {
            "y": y.ravel(),
            "x1": x1.ravel(),
            "x2": x2.ravel(),
            "year": np.repeat(np.arange(T), N),
            "unit": np.tile(np.arange(N), T),
        }
    )
    return df, sp.csr_matrix(W)


def _model(cls, data, formula="y ~ x1 + x2", **kwargs):
    df, W = data
    return cls(formula, data=df, W=W, unit_col="unit", time_col="year", **kwargs)


@pytest.fixture(scope="module")
def data():
    return _panel()


# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", MODELS)
def test_double_is_spatial_effects_with_durbin_means(cls, data):
    double = _model(cls, data, unit_effects="double")
    written_out = _model(cls, data, unit_effects="spatial", mundlak="durbin")
    assert double._unit_effects == written_out._unit_effects == "spatial"
    assert double._mundlak_names == written_out._mundlak_names
    np.testing.assert_array_equal(double._X, written_out._X)


@pytest.mark.parametrize("mundlak", [False, True, "durbin"])
def test_mundlak_columns_are_the_unit_means(data, mundlak):
    df, W = data
    m = _model(SAR, data, unit_effects="random", mundlak=mundlak)
    means = df.groupby("unit")[["x1", "x2"]].mean().to_numpy()
    expected = {"x1_mean": means[:, 0], "x2_mean": means[:, 1]} if mundlak else {}
    if mundlak == "durbin":
        expected |= {f"W_{name}": W @ v for name, v in list(expected.items())}
    assert m._feature_names == ["Intercept", "x1", "x2", *expected]
    assert m._mundlak_names == list(expected)
    for name, values in expected.items():
        column = m._X[:, m._feature_names.index(name)].reshape(4, -1)
        np.testing.assert_allclose(column, np.tile(values, (4, 1)), atol=1e-12)


@pytest.mark.parametrize("cls", [SLX, SDM, SDEM])
def test_the_lagged_covariates_have_unit_means_too(cls, data):
    """Without them the lag's coefficient absorbs effects that follow neighbors'
    means.  They are the lags of the covariates' means, so ``True`` adds what
    ``"durbin"`` does when every covariate is lagged."""
    correlated = _model(cls, data, unit_effects="random", mundlak=True)
    durbin = _model(cls, data, unit_effects="random", mundlak="durbin")
    assert correlated._mundlak_names == ["x1_mean", "x2_mean", "W_x1_mean", "W_x2_mean"]
    assert durbin._mundlak_names == correlated._mundlak_names
    # The lags in the outcome equation stay those of the covariates alone.
    assert correlated._wx_feature_names == ["x1", "x2"]


def test_only_time_varying_and_lagged_covariates_get_means(data):
    """A covariate constant within units is its own mean, and ``durbin_vars``
    limits which means are lagged."""
    df, W = data
    df = df.assign(area=np.tile(np.random.default_rng(1).normal(size=36), 4))
    m = _model(
        SDM,
        (df, W),
        "y ~ x1 + x2 + area",
        unit_effects="random",
        mundlak=True,
        durbin_vars=["x1", "area"],
    )
    assert m._mundlak_names == ["x1_mean", "x2_mean", "W_x1_mean"]
    assert m._wx_feature_names == ["x1", "area"]


def test_time_effects_absorb_covariates_that_vary_only_over_time(data):
    df, W = data
    df = df.assign(shock=df["year"] ** 2 / 4.0)
    with pytest.warns(UserWarning, match="absorbed by the time effects"):
        m = _model(
            SDM,
            (df, W),
            "y ~ x1 + shock + x2",
            unit_effects="random",
            time_effects=True,
        )
    assert m._feature_names == ["Intercept", "x1", "x2"]
    assert m._wx_feature_names == ["x1", "x2"]
    np.testing.assert_allclose(m._WX[:36, 1], W @ df["x2"].to_numpy()[:36])
    # A dummy for every period but the first.
    assert m._D_tau.shape == (144, 3)
    np.testing.assert_array_equal(m._D_tau.sum(axis=0), [36, 36, 36])


REFUSALS = [
    ({"unit_effects": "double", "mundlak": True}, ValueError, "drop mundlak"),
    ({"unit_effects": "random", "mundlak": "both"}, ValueError, "mundlak must be"),
    ({"unit_effects": "fixed", "mundlak": True}, ValueError, "mundlak needs random"),
    ({"mundlak": True}, ValueError, "mundlak needs random"),
    ({"unit_effects": "spatial", "robust": True}, NotImplementedError, "normal errors"),
    ({"unit_effects": "double", "robust": True}, NotImplementedError, "normal errors"),
    ({"unit_effects": "spatial", "centered": True}, ValueError, "centered applies"),
    ({"unit_effects": "spatial", "dynamic": True}, ValueError, "Nickell"),
    ({"unit_effects": "double", "dynamic": True}, ValueError, "Nickell"),
]


@pytest.mark.parametrize(("kwargs", "error", "match"), REFUSALS)
@pytest.mark.parametrize("cls", [OLS, SAR])
def test_refusals(cls, data, kwargs, error, match):
    with pytest.raises(error, match=match):
        _model(cls, data, **kwargs)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("unit_effects", ["random", "spatial", "double"])
def test_cross_sections_refuse_unit_effects(cls, data, unit_effects):
    df, W = data
    with pytest.raises(NotImplementedError, match="only in a panel"):
        cls("y ~ x1", data=df[df["year"] == 0], W=W, unit_effects=unit_effects)


def test_time_effects_need_the_level(data):
    with pytest.raises(ValueError, match="keep the formula's intercept"):
        _model(SAR, data, "y ~ 0 + x1", unit_effects="random", time_effects=True)


def test_spatial_effects_have_no_nuts_model(data):
    with pytest.raises(NotImplementedError, match="sampler='gibbs'"):
        _model(SAR, data, unit_effects="spatial").fit(sampler="nuts")


# ---------------------------------------------------------------------------
# After a fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls", MODELS)
def test_fit_reports_every_part(cls, data, backend):
    m = _model(cls, data, unit_effects="double", time_effects=True)
    idata = m.fit(
        draws=100,
        tune=100,
        chains=2,
        random_seed=0,
        n_jobs=1,
        progressbar=False,
        backend=backend,
        idata_kwargs={"log_likelihood": True},
    )
    post = idata.posterior
    spatial = {"rho"} if m._jacobian_param == "rho" else set()
    spatial |= {"lam"} if m._jacobian_param == "lam" else set()
    assert set(post.data_vars) == spatial | {
        "beta",
        "sigma",
        "time_effect",
        "unit_effect",
        "unit_effect_lam",
        "unit_effect_sd",
    }
    assert list(post["time"].values) == ["t1", "t2", "t3"]
    assert post["unit_effect"].shape == (2, 100, 36)
    assert idata.log_likelihood["obs"].shape == (2, 100, 144)
    # The means describe the effects, not the covariates.
    assert list(m.impacts().index) == ["x1", "x2"]

    # Residuals are the outcome's less every part of its conditional mean.
    df, W = data
    mean = {v: post[v].mean(("chain", "draw")).values for v in post.data_vars}
    fitted = m._design_matrix() @ mean["beta"] + np.tile(mean["unit_effect"], 4)
    fitted += np.repeat(np.r_[0.0, mean["time_effect"]], 36)
    if "rho" in mean:
        y = df["y"].to_numpy().reshape(4, -1)
        fitted += mean["rho"] * (W @ y.T).T.ravel()
    np.testing.assert_allclose(m.fitted_values(), fitted)


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------


def _exact_moments(model, draws, n=4000, seed=0):
    """Posterior means and sds of the covariance parameters, by importance sampling.

    The target is the density with everything else integrated out, which
    ``test_native_log_posterior`` checks against dense Gaussians; the proposal is
    a multivariate *t* on ``draws``.
    """
    fn, _, _, _ = native_log_posterior(model)
    rng, nu = np.random.default_rng(seed), 6.0
    q = draws.shape[1]
    L = np.linalg.cholesky(1.3 * np.cov(draws.T))
    z = rng.standard_normal((n, q)) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    points = draws.mean(axis=0) + z @ L.T
    log_w = np.array([fn(u) for u in points])
    log_w += 0.5 * (nu + q) * np.log1p((z**2).sum(axis=1) / nu)
    w = np.exp(log_w - logsumexp(log_w))
    mean = w @ points
    sd = np.sqrt(w @ (points - mean) ** 2)
    return mean, sd, np.sqrt(w**2 @ (points - mean) ** 2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("cls", "effects"),
    [(SAR, {"unit_effects": "spatial"}), (SEM, {"unit_effects": "double"})],
    ids=["SAR-spatial", "SEM-double"],
)
def test_draws_follow_the_exact_posterior(cls, effects, data, backend):
    model = _model(cls, data, **effects)
    post = model.fit(
        draws=3000,
        tune=1000,
        chains=4,
        random_seed=4,
        n_jobs=4,
        progressbar=False,
        backend=backend,
    ).posterior
    _, names, _, to_u = native_log_posterior(model)
    draws = to_u(post)
    mean, sd, se = _exact_moments(model, draws)
    for j, name in enumerate(names):
        u = draws[:, j].reshape(4, -1)
        error = np.hypot(se[j], sd[j] / np.sqrt(float(az.ess(u))))
        assert abs(u.mean() - mean[j]) < 4.5 * error, name
        assert u.std() / sd[j] == pytest.approx(1.0, abs=0.12), name


@pytest.mark.slow
@requires_jax
@pytest.mark.parametrize("time_effects", [False, True])
@pytest.mark.parametrize("cls", MODELS)
def test_numpy_and_jax_give_the_same_posterior(cls, time_effects, data):
    """Under a prior that bounds the intercept.

    As ``unit_effect_lam`` nears 1 the effects' level is free and the intercept
    trades off against it.  Under the default prior a few draws in a hundred then
    set the intercept's sd, which doubles from one seed to the next.
    """
    model = _model(
        cls,
        data,
        unit_effects="double",
        time_effects=time_effects,
        priors={"beta_mu": 0.0, "beta_sigma": 1.0},
    )
    run = dict(draws=4000, tune=1000, chains=4, progressbar=False)
    a, b = (
        model.fit(backend=backend, random_seed=seed, **run).posterior
        for seed, backend in enumerate(("numpy", "jax"))
    )
    assert_same_posterior(a, b, sorted(a.data_vars))


@pytest.mark.slow
@pytest.mark.parametrize("cls", [SAR, SEM])
def test_matches_multilevel(cls, data):
    """The same model as two levels, whose sampler shares none of this one's code."""
    df, W = data
    shared = {"beta_mu": 0.0, "beta_sigma": 5.0, "sigma2_beta": 1.0}
    panel = _model(
        cls,
        data,
        "y ~ x1",
        unit_effects="spatial",
        priors=shared | {"unit_effect_sd_nu": 3.0, "unit_effect_sd_scale": 2.0},
    )
    two_levels = Multilevel(
        Level("y ~ x1", data=df, W=sp.block_diag([W] * 4), process=cls.__name__),
        Level(W=W, key="unit", process="SEM"),
        priors=shared | {"sigma_nu": 3.0, "sigma_scale": 2.0},
    )
    run = dict(draws=6000, tune=2000, chains=4, progressbar=False)
    spatial = panel._jacobian_param
    a = panel.fit(random_seed=0, **run).posterior
    b = two_levels.fit(random_seed=1, **run).posterior
    b = b.to_dataset().rename(
        {
            f"{spatial}_0": spatial,
            "lam_1": "unit_effect_lam",
            "sigma_0": "sigma",
            "sigma_1": "unit_effect_sd",
            "beta_0": "beta",
        }
    )
    assert_same_posterior(
        a, b, [spatial, "unit_effect_lam", "sigma", "unit_effect_sd", "beta"]
    )


@pytest.mark.validation
@pytest.mark.parametrize("cls", [SDM, SDEM])
def test_nuts_and_gibbs_give_the_same_posterior(cls, data):
    kw = dict(unit_effects="random", mundlak=True, time_effects=True)
    run = dict(draws=3000, tune=1500, chains=4, progressbar=False)
    a = _model(cls, data, **kw).fit(sampler="gibbs", random_seed=0, **run).posterior
    b = _model(cls, data, **kw).fit(sampler="nuts", random_seed=1, **run).posterior
    spatial = "rho" if cls is SDM else "lam"
    assert_same_posterior(
        a, b, [spatial, "beta", "sigma", "unit_effect_sd", "time_effect"]
    )


# ---------------------------------------------------------------------------
# The LM tests at these effects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("time_effects", [False, True])
@pytest.mark.parametrize("unit_effects", ["random", "spatial", "double"])
@pytest.mark.parametrize("cls", MODELS)
def test_lm_tests_run_at_every_effect(cls, unit_effects, time_effects, data):
    m = _model(cls, data, unit_effects=unit_effects, time_effects=time_effects)
    m.fit(draws=60, tune=60, chains=1, progressbar=False, backend="numpy")
    table = m.spatial_diagnostics()
    assert np.isfinite(table[["statistic", "p_value"]].to_numpy()).all()
    assert m.spatial_diagnostics_decision(format="model")
