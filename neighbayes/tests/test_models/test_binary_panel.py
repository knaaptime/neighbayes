"""The latent SAR probit and logit as panels: random or spatially correlated
unit effects, time effects, and Mundlak terms (``mundlak=True`` or ``"durbin"``).

The chain's ``T`` path must equal the stacked path the two-part models use;
the spatially correlated effects' conditional draw must match its dense
Gaussian; and at ``n = 400``, ``T = 10`` the probit recovers ρ when the effects
carry a spatial field the projection cannot absorb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from neighbayes import dgp
from neighbayes.models import SAR, SARLogit, SARNegBin, SARProbit, SEMProbit
from neighbayes.models.priors import BinaryGibbsPriors
from neighbayes.samplers.binary_latent._core import LatentBinaryChain
from neighbayes.samplers.negbin_latent._core import UnitEffects

QUICK = dict(draws=40, tune=40, chains=1, progressbar=False, random_seed=0, n_jobs=1)


def _rook(n_side):
    return sp.csr_matrix(dgp.simulate_sar_probit(n_side=n_side, seed=0)["W_sparse"])


def _panel(n_side=6, T=4, rho=0.4, field=1.0, link="probit", seed=0):
    """A latent SAR panel whose unit effects follow the units' means and a field."""
    W = _rook(n_side)
    N = W.shape[0]
    rng = np.random.default_rng(seed)
    smooth = (sp.identity(N) - 0.6 * W).tocsc()
    x = spla.spsolve(smooth, rng.normal(size=N))[None, :] + rng.normal(size=(T, N))
    xbar = x.mean(axis=0) - x.mean()
    c = (
        xbar
        + field * spla.spsolve(smooth, rng.normal(size=N))
        + 0.5 * rng.normal(size=N)
    )
    noise = rng.logistic if link == "logit" else rng.standard_normal
    A = (sp.identity(N) - rho * W).tocsc()
    ystar = np.stack([spla.spsolve(A, x[t] + c + noise(size=N)) for t in range(T)])
    df = pd.DataFrame(
        {
            "y": (ystar > 0).astype(float).ravel(),
            "x": x.ravel(),
            "unit": np.tile(np.arange(N), T),
            "t": np.repeat(np.arange(T), N),
        }
    )
    return df, W


@pytest.mark.parametrize("cls", [SARProbit, SARLogit])
def test_designs(cls):
    df, W = _panel()
    kw = dict(data=df, W=W, unit_col="unit", time_col="t")
    m = cls("y ~ x", unit_effects="random", **kw)
    assert m._design == "latent"
    assert m._gibbs_key == ("binary_latent", "panel")
    assert list(m._feature_names) == ["Intercept", "x"]
    assert not m._spatial_effects
    m = cls("y ~ x", unit_effects="spatial", mundlak="durbin", time_effects=True, **kw)
    assert m._spatial_effects
    assert list(m._feature_names) == ["Intercept", "x", "x_mean", "W_x_mean"]
    assert m._mundlak_names == ["x_mean", "W_x_mean"]
    np.testing.assert_allclose(
        m._X[:36, 3], W @ m._X[:36, 2], atol=1e-12
    )  # W x̄, repeated each period
    assert cls("y ~ x", mundlak=True, unit_effects="random", **kw)._mundlak_names == [
        "x_mean"
    ]


def test_refusals():
    df, W = _panel()
    kw = dict(data=df, W=W, unit_col="unit", time_col="t")
    with pytest.raises(NotImplementedError, match="not fixed ones"):
        SARProbit("y ~ x", unit_effects="fixed", **kw)
    with pytest.raises(NotImplementedError, match="cross-section only"):
        SARProbit("y ~ x", unit_effects="random", latent=False, **kw)
    with pytest.raises(NotImplementedError, match="not implemented with a panel"):
        X = np.column_stack([np.ones(len(df)), df["x"]])
        SEMProbit(y=df["y"].to_numpy(), X=X, W=W, N=W.shape[0], T=4)
    with pytest.raises(NotImplementedError, match="dynamic"):
        SARProbit("y ~ x", dynamic=True, **kw)
    with pytest.raises(ValueError, match="mundlak must be"):
        SARProbit("y ~ x", unit_effects="random", mundlak="spatial", **kw)
    with pytest.raises(ValueError, match="mundlak needs"):
        SARProbit("y ~ x", mundlak=True, **kw)
    d = dgp.simulate_sar_probit(n_side=4, seed=0)
    with pytest.raises(ValueError, match="needs a panel"):
        SARProbit(y=d["y"], X=d["X"], W=d["W_sparse"], mundlak=True)
    with pytest.raises(NotImplementedError, match="takes no unit effects"):
        SARProbit(y=d["y"], X=d["X"], W=d["W_sparse"], unit_effects="random")
    # "spatial" never passes silently as no effects in a class without it.
    with pytest.raises(NotImplementedError, match="unit_effects='spatial'"):
        SAR(y=d["X"][:, 1], X=d["X"], W=d["W_sparse"], unit_effects="spatial", T=1)


def test_count_panels_take_durbin_terms():
    rng = np.random.default_rng(0)
    W = _rook(5)
    N, T = W.shape[0], 3
    df = pd.DataFrame(
        {
            "y": rng.poisson(2.0, size=N * T),
            "x": rng.normal(size=N * T),
            "unit": np.tile(np.arange(N), T),
            "t": np.repeat(np.arange(T), N),
        }
    )
    m = SARNegBin(
        "y ~ x",
        data=df,
        W=W,
        unit_col="unit",
        time_col="t",
        unit_effects="random",
        mundlak="durbin",
    )
    assert m._mundlak_names == ["x_mean", "W_x_mean"]


@pytest.mark.parametrize("cls", [SARProbit, SARLogit])
def test_fit_names_and_impacts(cls):
    df, W = _panel(link=cls._link)
    m = cls(
        "y ~ x",
        data=df,
        W=W,
        unit_col="unit",
        time_col="t",
        unit_effects="spatial",
        mundlak="durbin",
        time_effects=True,
    )
    post = m.fit(**QUICK).posterior
    for v in (
        "rho",
        "beta",
        "unit_effect",
        "unit_effect_sd",
        "unit_effect_lam",
        "time_effect",
    ):
        assert v in post.data_vars
    assert post["unit_effect"].shape[-1] == W.shape[0]
    assert post["time_effect"].shape[-1] == 3  # T - 1 beside unit effects
    assert np.all(np.abs(post["unit_effect_lam"].values) < 1.0)
    imp = m.impacts()
    assert list(imp.index) == ["x"]  # the Mundlak terms carry no impact
    assert m.fitted_probabilities().shape == (len(df),)


def test_chain_T_equals_the_stacked_chain():
    """``T`` > 1 is the two-part models' stacked chain, draw for draw."""
    df, W = _panel()
    N, T = W.shape[0], 4
    y = df["y"].to_numpy()
    X = np.column_stack([np.ones(N * T), df["x"].to_numpy()])
    omega = np.linalg.eigvals(W.toarray()).real

    def period(r):
        return float(np.log1p(-r * omega).sum())

    fx = UnitEffects(group=np.tile(np.arange(N), T), n_groups=N, mu=0.0, sd_scale=1.0)
    pri = BinaryGibbsPriors(
        beta_mu=np.zeros(2), beta_sigma=np.full(2, 5.0), rho_lower=-0.99, rho_upper=0.99
    )
    common = dict(y=y, X=X, process="sar", priors=pri, link="logit", unit_effects=fx)
    a = LatentBinaryChain(
        W=W, logdet_fn=period, rng=np.random.default_rng(3), T=T, **common
    )
    b = LatentBinaryChain(
        W=sp.kron(sp.identity(T), W, format="csr"),
        logdet_fn=lambda r: T * period(r),
        rng=np.random.default_rng(3),
        **common,
    )
    for it in range(30):
        a.sweep(it < 15)
        b.sweep(it < 15)
    np.testing.assert_allclose(a.par, b.par, rtol=1e-12)
    np.testing.assert_allclose(a.beta, b.beta, rtol=1e-12)
    np.testing.assert_allclose(a.c, b.c, rtol=1e-12)


def test_spatial_effects_draw_matches_its_gaussian():
    W = _rook(3)
    G, T = W.shape[0], 3
    rng = np.random.default_rng(1)
    group = np.tile(np.arange(G), T)
    fx = UnitEffects(
        group=group, n_groups=G, mu=0.3, sd_scale=1.0, W=W, logdet_fn=lambda r: 0.0
    )
    pri = BinaryGibbsPriors(
        beta_mu=np.zeros(1), beta_sigma=np.ones(1), rho_lower=-0.99, rho_upper=0.99
    )
    ch = LatentBinaryChain(
        y=np.ones(G * T),
        X=np.ones((G * T, 1)),
        W=W,
        process="sar",
        priors=pri,
        logdet_fn=lambda r: 0.0,
        rng=rng,
        link="probit",
        unit_effects=fx,
        T=T,
    )
    ch.lam_c, ch.sigma_c = 0.6, 0.8
    e = rng.normal(size=G * T)
    p = rng.gamma(2.0, 0.5, size=G * T)
    B = np.eye(G) - 0.6 * W.toarray()
    D = np.zeros((G * T, G))
    D[np.arange(G * T), group] = 1.0
    Q = D.T @ (p[:, None] * D) + B.T @ B / 0.64
    mean = np.linalg.solve(Q, D.T @ (p * e) + B.T @ B @ np.full(G, 0.3) / 0.64)
    draws = np.array([ch._draw_spatial_effects(e, p) for _ in range(20000)])
    cov = np.linalg.inv(Q)
    np.testing.assert_allclose(
        draws.mean(axis=0), mean, atol=4 * np.sqrt(cov.diagonal().max() / 20000) + 1e-3
    )
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.05 * cov.diagonal().max())


@pytest.mark.requires_jax
def test_jax_spatial_effects_draw_matches_its_gaussian():
    """The JAX sweep's joint draw of spatially correlated effects (sparsax on
    the upper-triangle pattern) is the dense Gaussian the NumPy draw is."""
    import jax
    import jax.numpy as jnp

    from neighbayes._jax_dispatch import ensure_x64
    from neighbayes.samplers.binary_latent._jax import (
        _spatial_effect_arrays,
        spatial_effects_draw,
    )

    ensure_x64()
    W = _rook(3)
    G, T = W.shape[0], 3
    rng = np.random.default_rng(1)
    group = np.tile(np.arange(G), T)
    fx = UnitEffects(group=group, n_groups=G, mu=0.3, sd_scale=1.0, W=W)
    d = _spatial_effect_arrays(fx)
    e = rng.normal(size=G * T)
    p = rng.gamma(2.0, 0.5, size=G * T)
    dpd = jnp.asarray(np.bincount(group, weights=p, minlength=G))
    pe = jnp.asarray(np.bincount(group, weights=p * e, minlength=G))
    B = np.eye(G) - 0.6 * W.toarray()
    D = np.zeros((G * T, G))
    D[np.arange(G * T), group] = 1.0
    Q = D.T @ (p[:, None] * D) + B.T @ B / 0.64
    mean = np.linalg.solve(Q, D.T @ (p * e) + B.T @ B @ np.full(G, 0.3) / 0.64)
    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    draws = np.asarray(
        jax.vmap(lambda k: spatial_effects_draw(d, 0.6, 0.64, 0.3, dpd, pe, k))(keys)
    )
    cov = np.linalg.inv(Q)
    np.testing.assert_allclose(
        draws.mean(axis=0), mean, atol=4 * np.sqrt(cov.diagonal().max() / 20000) + 1e-3
    )
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.05 * cov.diagonal().max())


_EFFECT_FORMS = {
    "random": dict(unit_effects="random"),
    "spatial": dict(unit_effects="spatial", mundlak="durbin"),
}


@pytest.mark.requires_jax
@pytest.mark.parametrize("cls", [SARProbit, SARLogit])
@pytest.mark.parametrize("form", list(_EFFECT_FORMS))
def test_jax_panel_fits_as_numpy(cls, form):
    """A JAX panel fit returns the NumPy fit's variables, in its shapes."""
    df, W = _panel()
    kw = dict(data=df, W=W, unit_col="unit", time_col="t", time_effects=True)
    posts = {
        b: cls("y ~ x", **kw, **_EFFECT_FORMS[form]).fit(backend=b, **QUICK).posterior
        for b in ("numpy", "jax")
    }
    assert set(posts["jax"].data_vars) == set(posts["numpy"].data_vars)
    for v in posts["numpy"].data_vars:
        assert posts["jax"][v].shape == posts["numpy"][v].shape, v
        assert np.all(np.isfinite(posts["jax"][v].values)), v


def _agree_mc(a, b, var, z=4.0, sd_tol=0.3, min_ess=400):
    """Two posteriors agree within Monte Carlo error (``test_hurdle``'s rule).

    Means within ``z`` combined MC standard errors; sds within ``sd_tol``
    where both have ``min_ess`` effective draws; the effects' sd on the log
    scale.
    """
    import arviz as az

    tf = np.log if var == "unit_effect_sd" else (lambda v: v)
    x = tf(a[var].values.reshape(a[var].shape[0], a[var].shape[1], -1))
    r = tf(b[var].values.reshape(b[var].shape[0], b[var].shape[1], -1))
    for j in range(x.shape[-1]):
        xa, ra = x[..., j], r[..., j]
        ex, er = float(az.ess(xa)), float(az.ess(ra))
        se = np.sqrt(xa.var() / ex + ra.var() / er)
        assert abs(xa.mean() - ra.mean()) < z * se, (var, j, xa.mean(), ra.mean(), se)
        if min(ex, er) >= min_ess:
            assert abs(xa.std() / ra.std() - 1.0) < sd_tol, (var, j)


@pytest.mark.validation
@pytest.mark.requires_jax
@pytest.mark.parametrize("cls", [SARProbit, SARLogit])
@pytest.mark.parametrize("form", list(_EFFECT_FORMS))
def test_panel_backends_agree(cls, form):
    """Both backends sample the same panel posterior: ρ, the coefficients, the
    period effects, the effects' sd and λ, within Monte Carlo error."""
    df, W = _panel(n_side=6, T=4, link="logit" if cls is SARLogit else "probit")
    kw = dict(data=df, W=W, unit_col="unit", time_col="t", time_effects=True)
    fit = dict(draws=4000, tune=1000, chains=4, progressbar=False, random_seed=3)
    posts = {
        b: cls("y ~ x", **kw, **_EFFECT_FORMS[form]).fit(backend=b, **fit).posterior
        for b in ("numpy", "jax")
    }
    names = ["rho", "beta", "time_effect", "unit_effect_sd"]
    if form == "spatial":
        names.append("unit_effect_lam")
    for v in names:
        _agree_mc(posts["numpy"], posts["jax"], v)


@pytest.mark.slow
def test_recovery_with_both_repairs():
    """Spatially correlated effects with the Durbin terms recover ρ on a field
    the projection cannot absorb; i.i.d. effects with them overstate it."""
    df, W = _panel(n_side=20, T=10, rho=0.4, field=2.0, seed=4)
    kw = dict(data=df, W=W, unit_col="unit", time_col="t", mundlak="durbin")
    fit = dict(draws=1000, tune=1000, chains=2, progressbar=False, random_seed=2)
    both = SARProbit("y ~ x", unit_effects="spatial", **kw).fit(**fit).posterior
    iid = SARProbit("y ~ x", unit_effects="random", **kw).fit(**fit).posterior
    assert abs(float(both["rho"].mean()) - 0.4) < 0.06
    assert float(iid["rho"].mean()) - float(both["rho"].mean()) > 0.08
