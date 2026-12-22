"""Reduced-form SAR hurdle NB: SARHurdleNegBin, the hurdle panels and the flow hurdle.

Fast tests pin the truncated-NB pieces, the DGPs, construction, and the API
of every class on short chains.  The ``slow`` tests check the augmentation
against quadrature, the binary half against ``SARLogit`` fit on ``d``, and
the Gibbs samplers against NUTS and against each other.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from neighbayes import dgp
from neighbayes.dgp.hurdle import truncated_negative_binomial
from neighbayes.models import HurdleNegBin, SARHurdleNegBin
from neighbayes.samplers.hurdle._truncated import (
    draw_missed_zeros,
    hurdle_loglik_pointwise,
    log_nb_zero,
    truncated_nb_loglik_pointwise,
)
from neighbayes.tests.helpers import effects_kwargs

QUICK = dict(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)


def _xs(n_side=8, seed=0, **kw):
    return dgp.simulate_sar_hurdle_negbin(n_side=n_side, seed=seed, **kw, latent=False)


def _panel(seed=1, **kw):
    return dgp.simulate_sar_hurdle_negbin(N=25, T=4, n_side=5, seed=seed, unit_effect_sd_zero=0.5, time_effect_sd_zero=0.3, **kw, unit_effects="random", unit_effect_sd=0.5, time_effects=True, time_effect_sd=0.3, latent=False)  # fmt: skip


def _agree(a, b, var, mean_tol=0.2, sd_tol=0.15):
    x = a[var].values.reshape(-1, *a[var].shape[2:])
    r = b[var].values.reshape(-1, *b[var].shape[2:])
    assert np.all(np.abs(x.mean(0) - r.mean(0)) < mean_tol * r.std(0)), var
    np.testing.assert_allclose(x.std(0), r.std(0), rtol=sd_tol, err_msg=var)


def _agree_mc(a, b, var, z=4.0, sd_tol=0.3, min_ess=400):
    """Two posteriors agree within Monte Carlo error.

    Means within ``z`` combined MC standard errors (``sd / sqrt(ESS)``); sds
    within ``sd_tol`` where both chains have at least ``min_ess`` effective
    draws (slowly mixing components are compared on means only).  Positive
    scale parameters (``alpha`` and the effect sds), heavy-tailed on small
    data, are compared on the log scale.
    """
    import arviz as az

    tf = (
        np.log
        if var in ("alpha", "unit_effect_sd", "unit_effect_sd_zero")
        else (lambda v: v)
    )
    x = tf(a[var].values.reshape(a[var].shape[0], a[var].shape[1], -1))
    r = tf(b[var].values.reshape(b[var].shape[0], b[var].shape[1], -1))
    for j in range(x.shape[-1]):
        xa, ra = x[..., j], r[..., j]
        ex, er = float(az.ess(xa)), float(az.ess(ra))
        se = np.sqrt(xa.var() / ex + ra.var() / er)
        assert abs(xa.mean() - ra.mean()) < z * se, (var, j, xa.mean(), ra.mean(), se)
        if min(ex, er) >= min_ess:
            assert abs(xa.std() / ra.std() - 1.0) < sd_tol, (var, j)


# ---------------------------------------------------------------------------
# Truncated NB pieces
# ---------------------------------------------------------------------------


class TestTruncated:
    def test_truncated_pmf_normalizes(self):
        y = np.arange(1, 4000, dtype=float)
        for mu, a in [(0.3, 2.0), (5.0, 0.5), (20.0, 3.0)]:
            ll = truncated_nb_loglik_pointwise(y, np.full(y.size, np.log(mu)), a)
            assert abs(np.exp(logsumexp(ll)) - 1.0) < 1e-8

    def test_missed_zeros_are_geometric(self):
        rng = np.random.default_rng(0)
        eta = np.full(200_000, np.log(0.7))
        p0 = np.exp(log_nb_zero(eta[:1], 2.0))[0]
        m = draw_missed_zeros(eta, 2.0, rng)
        assert m.min() == 0
        np.testing.assert_allclose(m.mean(), p0 / (1 - p0), rtol=0.02)

    def test_hurdle_loglik(self):
        y = np.array([0.0, 3.0])
        eta_b, eta_c = np.array([0.4, -0.2]), np.array([1.0, 1.0])
        ll = hurdle_loglik_pointwise(y, eta_b, eta_c, 2.0)
        assert np.isclose(ll[0], -np.logaddexp(0.0, 0.4))
        tnb = truncated_nb_loglik_pointwise(np.array([3.0]), np.array([1.0]), 2.0)
        assert np.isclose(ll[1], -np.logaddexp(0.0, 0.2) + tnb[0])


class TestDGP:
    def test_cross_section(self):
        from neighbayes.dgp.utils import spatial_filter_factor

        d = _xs(rho_zero=0.5, target_pi=0.6)
        expected = spatial_filter_factor(d["W_zero_sparse"], 0.5)(
            d["X_zero"] @ d["params_true"]["beta_zero"]
        )
        np.testing.assert_allclose(d["eta_zero"], expected, atol=1e-10)
        assert np.all((d["y"] > 0) == (d["d"] == 1))

    def test_truncated_draws_positive(self):
        y = truncated_negative_binomial(
            np.random.default_rng(0), np.full(5000, 0.05), 0.5
        )
        assert y.min() >= 1

    def test_panel(self):
        d = _panel(effect_corr=0.6)
        assert d["y"].shape == (100,) and np.all((d["y"] > 0) == (d["d"] == 1))
        assert {"unit_effect_zero", "time_effect_zero", "rho_zero", "beta_zero"} <= set(
            d["params_true"]
        )


# ---------------------------------------------------------------------------
# Generic machinery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("effects", ["groups", "periods", "intercept"])
def test_level_direction_shifts_eta(effects):
    from neighbayes.samplers._utils._glm_equation import MaterializedEquation
    from neighbayes.samplers._utils._group_effects import GroupEffects
    from neighbayes.samplers.count_panel import CountPanelFE
    from neighbayes.samplers.count_panel._filters import SARFilter

    d = _panel()
    N, T = 25, 4
    rng = np.random.default_rng(0)
    groups = GroupEffects(np.tile(np.arange(N), T), N, 0.0, 1.0)
    D = np.kron(np.eye(T), np.ones((N, 1)))
    X = d["X"] if effects == "intercept" else d["X"][:, 1:]
    fe = {
        "groups": CountPanelFE(groups=groups),
        "periods": CountPanelFE(D_tau=D),
        "intercept": CountPanelFE(),
    }[effects]
    k = X.shape[1] + fe.n_tau
    c = rng.normal(size=N) if effects == "groups" else None
    eq = MaterializedEquation(
        X, SARFilter(d["W_sparse"], T, -0.9, 0.9), np.zeros(k), np.ones(k), fe,
        theta=rng.normal(size=k), c=c, params={"rho": 0.3}, rng=rng,
    )  # fmt: skip
    v, log_prior, apply = eq.level_direction()
    before = eq.eta.copy()
    apply(0.7)
    np.testing.assert_allclose(eq.eta, eq._eta_of(eq.U), atol=1e-10)
    np.testing.assert_allclose(eq.eta, before + 0.7 * v, atol=1e-10)


# ---------------------------------------------------------------------------
# SARHurdleNegBin
# ---------------------------------------------------------------------------


class TestSARHurdleNB:
    def test_api(self):
        d = _xs()
        m = SARHurdleNegBin(
            y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False
        )
        idata = m.fit(idata_kwargs={"log_likelihood": True}, **QUICK)
        assert {"rho", "rho_zero", "beta", "beta_zero", "alpha"} <= set(
            idata.posterior.data_vars
        )
        assert idata["log_likelihood"]["obs"].shape[-1] == d["y"].size
        assert m.activation_probabilities(draws=5).shape == d["y"].shape
        assert np.all(m.positive_mean(draws=5) >= 1.0)
        pp = m.posterior_predictive(n_draws=4, random_seed=0)
        assert pp.shape == (4, d["y"].size) and pp.min() >= 0
        for eq in ("count", "zero"):
            assert len(m.impacts(eq)) == 1

    @pytest.mark.parametrize("sampler", ["gibbs", "nuts"])
    def test_alpha_fixed(self, sampler):
        d = _xs()
        m = SARHurdleNegBin(
            y=d["y"],
            X=d["X"],
            W=d["W_graph"],
            priors={"alpha_fixed": 7.0},
            latent=False,
        )
        post = m.fit(sampler=sampler, **QUICK).posterior
        assert np.all(post["alpha"].values == 7.0)

    def test_names_and_formula(self):
        d = _xs()
        df = pd.DataFrame({"y": d["y"], "x1": d["X"][:, 1], "z1": d["X_zero"][:, 1]})
        m = SARHurdleNegBin(
            formula="y ~ x1", data=df, formula_zero="~ z1", W=d["W_graph"], latent=False
        )
        assert m._sel_feature_names == ["Intercept", "z1"]
        post = m.fit(**QUICK).posterior
        assert list(post["beta_zero"].coords["coefficient_zero"].values) == [
            "Intercept",
            "z1",
        ]

    def test_guards(self):
        d = _xs()
        with pytest.raises(ValueError, match="positive count"):
            SARHurdleNegBin(
                y=np.zeros_like(d["y"]), X=d["X"], W=d["W_graph"], latent=False
            )
        with pytest.raises(ValueError, match="integer"):
            SARHurdleNegBin(y=d["y"] + 0.5, X=d["X"], W=d["W_graph"], latent=False)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def test_panel_zero_formula_keeps_row_order():
    # Unit labels out of sorted order: both designs must stay in W's order.
    d = _panel()
    labels = np.random.default_rng(0).permutation(25)
    df = pd.DataFrame(
        {
            "y": d["y"],
            "x1": d["X"][:, 1],
            "z1": d["X_zero"][:, 1],
            "u": labels[d["unit"]],
            "t": d["time"],
        }
    )
    m = SARHurdleNegBin(
        formula="y ~ x1",
        data=df,
        formula_zero="~ z1",
        W=d["W_graph"],
        unit_col="u",
        time_col="t",
        latent=False,
    )
    np.testing.assert_array_equal(m._y, d["y"])
    np.testing.assert_array_equal(m._Z[:, 1], d["X_zero"][:, 1])


@pytest.mark.parametrize("cls", [SARHurdleNegBin, HurdleNegBin])
@pytest.mark.parametrize("effects", [0, 1, 2, 3])
@pytest.mark.parametrize("sampler", ["gibbs", "nuts"])
def test_hurdle_panel_api(cls, effects, sampler):
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = cls(
            latent=False,
            y=d["y"],
            X=d["X"],
            X_zero=d["X_zero"],
            W=d["W_sparse"],
            N=25,
            T=4,
            **effects_kwargs(effects, treatment="random"),
        )
        post = m.fit(sampler=sampler, **QUICK).posterior
    names = set(post.data_vars)
    assert {"beta", "beta_zero", "alpha"} <= names
    assert ("rho" in names) == (cls is SARHurdleNegBin)
    for z in ("", "_zero"):
        assert ("unit_effect" + z in names) == (effects in (1, 3))
        assert ("time_effect" + z in names) == (effects in (2, 3))
    assert m.posterior_predictive(n_draws=2, random_seed=0).shape == (2, 100)


def test_hurdle_panel_registry_and_storage():
    from neighbayes.samplers._registry import resolve

    assert resolve("hurdle", "panel") is not None
    assert resolve("hurdle", "cross_section") is not None
    d = _panel()
    m = SARHurdleNegBin(
        unit_effects="random",
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_sparse"],
        N=25,
        T=4,
        latent=False,
    )
    idata = m.fit(store_effects=False, **QUICK)
    assert "unit_effect" not in idata.posterior.data_vars
    assert {"unit_effect_summary", "unit_effect_summary_zero"} <= set(idata.children)
    assert m.activation_probabilities(draws=3).shape == (100,)


def test_hurdle_panel_absorbs_and_warns():
    d = _panel()
    trend = np.repeat(np.arange(4.0), 25)  # varies only over time
    Z = np.column_stack([d["X_zero"], np.tile(np.arange(25.0), 4), trend])
    with pytest.warns(
        UserWarning, match="absorbed by the period effects in the zero part"
    ):
        m = SARHurdleNegBin(
            unit_effects="random",
            time_effects=True,
            y=d["y"],
            X=d["X"],
            X_zero=Z,
            W=d["W_sparse"],
            N=25,
            T=4,
            latent=False,
        )
    # Unit effects absorb nothing; the period effects absorb the trend.
    assert m._Z.shape[1] == 3
    y = d["y"].copy()
    y.reshape(4, 25)[:, 0] = 0  # unit 0 never positive
    with pytest.warns(UserWarning, match="never switch"):
        SARHurdleNegBin(
            unit_effects="random",
            y=y,
            X=d["X"],
            X_zero=d["X_zero"],
            W=d["W_sparse"],
            N=25,
            T=4,
            latent=False,
        )


def test_hurdle_panel_learned_sds_and_mundlak():
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBin(unit_effects="random",
            y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_sparse"], N=25, T=4, mundlak=True,
            latent=False,
        )  # fmt: skip
    assert m._feature_names[-1].endswith("_mean")
    assert m._sel_feature_names[-1].endswith("_mean")
    for sampler in ("gibbs", "nuts"):
        post = m.fit(sampler=sampler, **QUICK).posterior
        assert {"unit_effect_sd", "unit_effect_sd_zero"} <= set(post.data_vars)
    assert len(m.impacts("zero")) == 1  # the mean is not an effect


# ---------------------------------------------------------------------------
# Slow: exactness
# ---------------------------------------------------------------------------


def _quadrature(y, prior_sd=2.5, a_sigma=2.5, a_nu=3.0):
    bg = np.linspace(-12.0, 6.0, 901)
    lg = np.linspace(-8.0, 7.0, 301)
    LP = np.empty((bg.size, lg.size))
    for j, la in enumerate(lg):
        a = np.exp(la)
        prior = la - 0.5 * (a_nu + 1) * np.log1p(a * a / (a_nu * a_sigma**2))
        for i, b in enumerate(bg):
            LP[i, j] = truncated_nb_loglik_pointwise(y, np.full(y.size, b), a).sum()
        LP[:, j] += prior - 0.5 * (bg / prior_sd) ** 2
    W = np.exp(LP - logsumexp(LP))
    wb, wa, A = W.sum(1), W.sum(0), np.exp(lg)
    mb, ma = wb @ bg, wa @ A
    return (mb, np.sqrt(wb @ (bg - mb) ** 2)), (ma, np.sqrt(wa @ (A - ma) ** 2))


@pytest.mark.validation
@pytest.mark.parametrize("mu", [0.3, 1.0, 5.0])
def test_truncated_count_matches_quadrature(mu):
    """Intercept-only count half through the full kernel vs a 2-D quadrature.

    At ``μ = 0.3`` the positives are mostly ones and ``(β₀, α)`` lie on a
    ridge; the joint level/α slice is what lets the chain cover it.
    α's sd has a long right tail there and the widest Monte Carlo error.
    """
    from neighbayes.samplers.count_panel import CountPanelFE
    from neighbayes.samplers.count_panel._filters import NoFilter
    from neighbayes.samplers.hurdle._generic import HurdlePriors, run_chain

    rng = np.random.default_rng(42)
    y = truncated_negative_binomial(rng, np.full(200, mu), 2.0).astype(float)
    y = np.concatenate([y, np.zeros(50)])  # the binary half needs both outcomes
    one = np.ones((y.size, 1))
    priors = HurdlePriors(
        gamma_mu=np.zeros(1), gamma_sigma=np.full(1, 2.5),
        theta_mu=np.zeros(1), theta_sigma=np.full(1, 2.5),
    )  # fmt: skip
    outs = [
        run_chain(
            y,
            one,
            one,
            NoFilter(),
            NoFilter(),
            CountPanelFE(),
            CountPanelFE(),
            priors,
            6000,
            1500,
            rng=np.random.default_rng(s),
        )  # fmt: skip
        for s in range(4)
    ]
    b = np.concatenate([o["beta"][:, 0] for o in outs])
    a = np.concatenate([o["alpha"] for o in outs])
    (qb, sb), (qa, sa) = _quadrature(y[y > 0])
    assert abs(b.mean() - qb) < 0.1 * sb and abs(b.std() / sb - 1) < 0.1
    assert abs(a.mean() - qa) < 0.1 * sa and abs(a.std() / sa - 1) < 0.2


@pytest.mark.validation
def test_binary_half_matches_sar_logit():
    """With unlinked halves the binary half is exactly SARLogit fit on d."""
    from neighbayes.models import SARLogit

    d = _xs(n_side=15, seed=3, rho_zero=0.4)
    m = SARHurdleNegBin(
        y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False
    )
    lo, hi = m._bounds("rho_zero")
    h = m.fit(draws=3000, tune=1000, chains=4, progressbar=False, random_seed=1)
    logit = SARLogit(
        y=d["d"],
        X=d["X_zero"],
        W=d["W_graph"],
        priors={"rho_lower": lo, "rho_upper": hi},
        latent=False,
    )
    r = logit.fit(draws=3000, tune=1000, chains=4, progressbar=False, random_seed=2)
    hp, rp = h.posterior, r.posterior
    x, ref = hp["rho_zero"].values.ravel(), rp["rho"].values.ravel()
    assert abs(x.mean() - ref.mean()) < 0.15 * ref.std()
    np.testing.assert_allclose(x.std(), ref.std(), rtol=0.15)
    g, gr = hp["beta_zero"].values.reshape(-1, 2), rp["beta"].values.reshape(-1, 2)
    assert np.all(np.abs(g.mean(0) - gr.mean(0)) < 0.15 * gr.std(0))
    np.testing.assert_allclose(g.std(0), gr.std(0), rtol=0.15)


@pytest.mark.validation
@pytest.mark.parametrize("alpha_fixed", [None, 5.0])
def test_sarhurdle_gibbs_matches_nuts(alpha_fixed):
    d = _xs(n_side=10, seed=4)
    priors = {} if alpha_fixed is None else {"alpha_fixed": alpha_fixed}
    m = SARHurdleNegBin(
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_graph"],
        priors=priors,
        latent=False,
    )
    g = m.fit(draws=4000, tune=1000, chains=4, progressbar=False, random_seed=1)
    n = m.fit(
        sampler="nuts", draws=2000, tune=1500, chains=4, progressbar=False,
        random_seed=2, target_accept=0.95,
    )  # fmt: skip
    for var in ("rho", "rho_zero", "beta", "beta_zero") + (
        ("alpha",) if alpha_fixed is None else ()
    ):
        _agree(g.posterior, n.posterior, var)


@pytest.mark.validation
def test_hurdle_panel_gibbs_matches_nuts():
    d = _panel(seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBin(
            unit_effects="random",
            time_effects=True,
            y=d["y"],
            X=d["X"],
            X_zero=d["X_zero"],
            W=d["W_sparse"],
            N=25,
            T=4,
            latent=False,
        )
    g = m.fit(draws=4000, tune=1000, chains=4, progressbar=False, random_seed=1)
    n = m.fit(
        sampler="nuts", draws=2000, tune=1500, chains=4, progressbar=False,
        random_seed=2, target_accept=0.95,
    )  # fmt: skip
    for var in ("rho", "rho_zero", "beta", "beta_zero", "alpha", "time_effect",
                "time_effect_zero", "unit_effect", "unit_effect_zero"):  # fmt: skip
        _agree(g.posterior, n.posterior, var, mean_tol=0.25, sd_tol=0.2)


# ---------------------------------------------------------------------------
# Flow hurdle
# ---------------------------------------------------------------------------


def _flow(T=1, seed=2, n=6, **kw):
    return dgp.simulate_sar_hurdle_negbin_flow(n=n, T=T, seed=seed, beta_d=[0.4, 0.4], beta_o=[0.4, 0.4], gamma_dist=-0.4, alpha=3.0, **kw, separable=True)  # fmt: skip


def _flow_panel_data(n=5, T=3, seed=5):
    return _flow(
        T=T, n=n, seed=seed, pair_effects="random", pair_effect_sd=0.5,
        time_effects=True, time_effect_sd=0.3, pair_effect_sd_zero=0.5, time_effect_sd_zero=0.3,
    )  # fmt: skip


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax), "nuts"]
)
def test_flow_hurdle_cross_section(backend):
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow()
    m = SARHurdleNegBinFlow(
        d["y_vec"], d["X"], d["G"], separable=True, col_names=d["col_names"]
    )
    kw = {"sampler": "nuts"} if backend == "nuts" else {"backend": backend}
    idata = m.fit(idata_kwargs={"log_likelihood": True}, **kw, **QUICK)
    names = set(idata.posterior.data_vars)
    assert {
        "rho_d_zero",
        "rho_o_zero",
        "rho_d",
        "rho_o",
        "beta",
        "beta_zero",
        "alpha",
    } <= names
    assert idata["log_likelihood"]["obs"].shape[-1] == d["y_vec"].size
    assert m.impacts("zero", draws=5).shape[0] > 0
    assert m.positive_mean(draws=3).shape == (36,)


@pytest.mark.parametrize("effects", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax), "nuts"]
)
def test_flow_hurdle_panel(effects, backend):
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow_panel_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBinFlow(
            d["y"],
            d["X"],
            d["G"],
            separable=True,
            T=3,
            col_names=d["col_names"],
            **effects_kwargs(effects, "pair_effects", "random"),
        )
        kw = {"sampler": "nuts"} if backend == "nuts" else {"backend": backend}
        post = m.fit(**kw, **QUICK).posterior
    names = set(post.data_vars)
    for z in ("", "_zero"):
        assert ("pair_effect" + z in names) == (effects in (1, 3))
        assert ("pair_effect_sd" + z in names) == (effects in (1, 3))
        assert ("time_effect" + z in names) == (effects in (2, 3))
    assert m.posterior_predictive(n_draws=2, random_seed=0).shape == (2, 75)


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_flow_hurdle_alpha_fixed_and_summaries(backend):
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow_panel_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBinFlow(
            d["y"], d["X"], d["G"], separable=True, pair_effects="random", T=3, col_names=d["col_names"], priors={"alpha_fixed": 4.0},
        )  # fmt: skip
        idata = m.fit(backend=backend, store_effects=False, **QUICK)
    assert np.all(idata.posterior["alpha"].values == 4.0)
    assert {"pair_effect_summary", "pair_effect_summary_zero"} <= set(idata.children)


def test_flow_target_pi_reports_the_generating_beta_zero():
    """``target_pi`` shifts the selection intercept inside the filter, and reports it."""
    from neighbayes.dgp.flows import _graph_to_csr

    f = dgp.simulate_sar_hurdle_negbin_flow(
        n=6, T=2, rho_d_zero=0.4, rho_o_zero=0.3, target_pi=0.6, seed=3, separable=True
    )
    W = _graph_to_csr(f["G"]).toarray()
    eye = np.eye(W.shape[0])
    A = np.kron(eye - 0.3 * W, eye - 0.4 * W)
    Xt = f["X"].reshape(2, A.shape[0], -1)
    expected = np.concatenate([np.linalg.solve(A, x @ f["beta_zero"]) for x in Xt])
    np.testing.assert_allclose(f["eta_zero"], expected, atol=1e-10)


def test_flow_hurdle_guards():
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow()
    with pytest.raises(NotImplementedError, match="only in a panel"):
        SARHurdleNegBinFlow(
            d["y_vec"], d["X"], d["G"], separable=True, pair_effects="random"
        )
    with pytest.raises(ValueError, match="rows"):
        SARHurdleNegBinFlow(
            d["y_vec"], d["X"], d["G"], separable=True, X_zero=np.ones((5, 1))
        )
    with pytest.raises(ValueError, match="positive count"):
        SARHurdleNegBinFlow(np.zeros_like(d["y_vec"]), d["X"], d["G"], separable=True)
    m = SARHurdleNegBinFlow(
        d["y_vec"],
        d["X"],
        d["G"],
        separable=True,
        T=1,
        X_zero=d["X"][:, :2],
        col_names=d["col_names"],
    )
    m.fit(**QUICK)
    with pytest.raises(NotImplementedError, match="flow design"):
        m.impacts("zero")


@pytest.mark.validation
def test_flow_hurdle_structured_matches_generic():
    """The structured n × n sweep against the materialized-U kernel (pair effects)."""
    from neighbayes.models import SARHurdleNegBinFlow
    from neighbayes.samplers.hurdle._generic import HurdlePriors, run_chain
    from neighbayes.tests.helpers import FlowSeparableFilter

    # Enough positive weeks per pair that the count half is identified; on a
    # tiny panel (~2 positive weeks per pair) both samplers mix too slowly
    # for a tight comparison.
    d = _flow(
        T=6, n=8, seed=7, target_pi=0.7, pair_effects="random", pair_effect_sd=0.5,
        time_effects=True, time_effect_sd=0.3, pair_effect_sd_zero=0.5, time_effect_sd_zero=0.3,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBinFlow(
            d["y"],
            d["X"],
            d["G"],
            separable=True,
            pair_effects="random",
            time_effects=True,
            T=6,
            col_names=d["col_names"],
        )
    s = m.fit(
        draws=4000, tune=1000, chains=4, progressbar=False, random_seed=1
    ).posterior
    pr = m._hurdle_flow_priors()
    fp, sp_ = m._count_fe_priors(), m._sel_fe_priors()
    fe_c, fe_b = m._count_fe_spec(), m._sel_fe_spec()
    nt = fe_c.n_tau
    priors = HurdlePriors(
        gamma_mu=np.concatenate([pr.gamma_mu, np.full(nt, sp_["time_effect_mu"])]),
        gamma_sigma=np.concatenate([pr.gamma_sigma, np.full(nt, sp_["time_effect_sigma"])]),
        theta_mu=np.concatenate([pr.beta_mu, np.full(nt, fp["time_effect_mu"])]),
        theta_sigma=np.concatenate([pr.beta_sigma, np.full(nt, fp["time_effect_sigma"])]),
        alpha_sigma=pr.alpha_sigma, alpha_nu=pr.alpha_nu,
    )  # fmt: skip
    filt = lambda: FlowSeparableFilter(m._W_sparse, 6, -0.999, 0.999)  # noqa: E731
    outs = [
        run_chain(
            m._y,
            m._X,
            m._Z,
            filt(),
            filt(),
            fe_c,
            fe_b,
            priors,
            4000,
            1000,
            rng=np.random.default_rng(10 + c),
        )  # fmt: skip
        for c in range(4)
    ]
    for var, key in (
        ("rho_d", "rho_d"),
        ("rho_d_zero", "rho_d_zero"),
        ("alpha", "alpha"),
    ):
        x, r = s[var].values.ravel(), np.concatenate([o[key] for o in outs])
        assert abs(x.mean() - r.mean()) < 0.2 * r.std(), var
        np.testing.assert_allclose(x.std(), r.std(), rtol=0.15, err_msg=var)
    for var in ("beta", "beta_zero"):
        x = s[var].values.reshape(-1, s[var].shape[-1])
        r = np.concatenate([o[var] for o in outs])
        assert np.all(np.abs(x.mean(0) - r.mean(0)) < 0.2 * r.std(0)), var
        np.testing.assert_allclose(x.std(0), r.std(0), rtol=0.15, err_msg=var)


@pytest.mark.validation
def test_flow_hurdle_matches_nuts():
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow(n=7, seed=3)
    m = SARHurdleNegBinFlow(
        d["y_vec"], d["X"], d["G"], separable=True, col_names=d["col_names"]
    )
    g = m.fit(draws=4000, tune=1000, chains=4, progressbar=False, random_seed=1)
    n = m.fit(
        sampler="nuts", draws=2000, tune=1500, chains=4, progressbar=False,
        random_seed=2, target_accept=0.95,
    )  # fmt: skip
    for var in ("rho_d", "rho_o", "rho_d_zero", "rho_o_zero", "beta", "beta_zero"):
        _agree(g.posterior, n.posterior, var)
    # α is heavy-tailed on a few small positive counts; compare it on the log scale.
    la, lr = np.log(g.posterior["alpha"].values), np.log(n.posterior["alpha"].values)
    assert abs(la.mean() - lr.mean()) < 0.2 * lr.std()
    np.testing.assert_allclose(la.std(), lr.std(), rtol=0.15)


@pytest.mark.validation
@pytest.mark.requires_jax
def test_flow_hurdle_jax_matches_numpy():
    from neighbayes.models import SARHurdleNegBinFlow

    d = _flow_panel_data(n=6, T=4, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBinFlow(
            d["y"],
            d["X"],
            d["G"],
            separable=True,
            pair_effects="random",
            time_effects=True,
            T=4,
            col_names=d["col_names"],
        )
    fit = dict(draws=3000, tune=1000, chains=4, progressbar=False)
    a = m.fit(backend="numpy", random_seed=1, n_jobs=4, **fit).posterior
    b = m.fit(backend="jax", random_seed=2, **fit).posterior
    for var in ("rho_d", "rho_o", "rho_d_zero", "rho_o_zero", "beta", "beta_zero", "alpha",
                "time_effect", "time_effect_zero", "pair_effect_sd", "pair_effect_sd_zero"):  # fmt: skip
        _agree_mc(b, a, var)


@pytest.mark.slow
@pytest.mark.requires_jax
def test_flow_hurdle_panel_recovers_sparse_flows():
    """Sparse flows with pair effects in both halves: the hurdle recovers both.

    About three positive weeks per pair.  Under a fixed, wide prior on the pair
    effects this gave α ≈ 1.5 against a true 3 and ρ several sds off (an
    incidental-parameter effect, with ρ drifting toward 1 on some seeds); the
    pooled effects with a learned sd recover them.
    """
    import arviz as az

    from neighbayes.models import SARHurdleNegBinFlow

    n, T = 20, 8
    d = _flow(
        T=T, n=n, seed=8, rho_d_zero=0.3, rho_o_zero=0.2, target_pi=0.4, pair_effects="random",
        pair_effect_sd=1.0, time_effects=True, time_effect_sd=0.3, pair_effect_sd_zero=1.0, time_effect_sd_zero=0.3,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARHurdleNegBinFlow(
            d["y"],
            d["X"],
            d["G"],
            separable=True,
            pair_effects="random",
            time_effects=True,
            T=T,
            col_names=d["col_names"],
        )
    post = m.fit(
        draws=3000, tune=1000, chains=4, progressbar=False, random_seed=1,
        backend="jax",
    ).posterior  # fmt: skip
    truth = {
        "rho_d_zero": 0.3,
        "rho_o_zero": 0.2,
        "rho_d": 0.3,
        "rho_o": 0.2,
        "alpha": 3.0,
    }
    for var, value in truth.items():
        x = post[var].values
        assert abs(x.mean() - value) < 3.0 * x.std(), var
        assert float(az.rhat(x)) < 1.05, var
    keep = m._sel_keep if m._sel_keep is not None else np.arange(len(d["beta_zero"]))
    g = post["beta_zero"].values
    for j, value in enumerate(np.asarray(d["beta_zero"])[keep]):
        assert abs(g[..., j].mean() - value) < 3.0 * g[..., j].std(), j
        assert float(az.rhat(g[..., j])) < 1.05, j
