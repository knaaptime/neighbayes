"""Zero-inflated NB models: SARZINB, the ZINB panels and the flow ZINB.

Fast tests pin construction, the bugs fixed on 2026-10-03 (prior keys rejected,
the DGP's selection noise, the JAX α support), ``alpha_fixed`` on every sampler,
and the API of every class on short chains.  The ``slow`` tests check the Gibbs
samplers against NUTS and against each other.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from neighbayes import dgp
from neighbayes.models import SARZINB, ZINB, SARZINBFlow
from neighbayes.tests.helpers import effects_kwargs, flow_form

sar_zinb_flow = flow_form(SARZINBFlow, separable=True)


QUICK = dict(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)
A = 23.0


def _xs(n_side=7, seed=0):
    return dgp.simulate_sar_zinb(n_side=n_side, seed=seed, latent=False)


def _panel(seed=1):
    return dgp.simulate_sar_zinb(
        N=25,
        T=3,
        n_side=5,
        seed=seed,
        unit_effects="random",
        unit_effect_sd=0.5,
        time_effects=True,
        time_effect_sd=0.3,
        latent=False,
    )


def _flow(T=1, seed=2, **kw):
    return dgp.simulate_sar_zinb_flow(n=4, T=T, seed=seed, **kw, separable=True)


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
# Bugs fixed 2026-10-03
# ---------------------------------------------------------------------------


class TestFixes:
    def test_documented_prior_keys_are_accepted(self):
        d = _xs()
        priors = {
            "beta_mu_zero": 0.0,
            "beta_sigma_zero": 2.0,
            "rho_lower_zero": -0.5,
            "rho_upper_zero": 0.9,
            "rho_lower": -0.5,
            "alpha_sigma": 1.5,
            "alpha_nu": 4.0,
            "alpha_fixed": A,
        }
        m = SARZINB(
            y=d["y"],
            X=d["X"],
            X_zero=d["X_zero"],
            W=d["W_graph"],
            priors=priors,
            latent=False,
        )
        pv = m._zinb_priors()
        assert pv.lam_lower == -0.5 and pv.alpha_fixed == A
        assert np.allclose(pv.gamma_sigma, 2.0)

    def test_zinb_dgp_selection_is_reduced_form(self):
        from neighbayes.dgp.utils import spatial_filter_factor

        d = dgp.simulate_sar_zinb(n_side=6, seed=3, rho_zero=0.3, latent=False)
        expected = spatial_filter_factor(d["W_sparse"], 0.3)(
            d["X_zero"] @ d["params_true"]["beta_zero"]
        )
        np.testing.assert_allclose(d["eta_zero"], expected, atol=1e-10)

    def test_logit_dgp_reduced_form_option(self):
        from neighbayes.dgp.utils import spatial_filter_factor

        d = dgp.simulate_sar_logit(n_side=6, seed=4, rho=0.3, latent=False)
        expected = spatial_filter_factor(d["W_sparse"], 0.3)(
            d["X"] @ d["params_true"]["beta"]
        )
        np.testing.assert_allclose(d["eta_true"], expected, atol=1e-10)

    def test_target_pi_reports_the_generating_gamma(self):
        """``target_pi`` once shifted η by a constant but γ₀ inside the filter."""
        from neighbayes.dgp.flows import _graph_to_csr
        from neighbayes.dgp.utils import spatial_filter_factor

        d = dgp.simulate_sar_zinb(
            n_side=6, seed=3, rho_zero=0.5, target_pi=0.4, latent=False
        )
        expected = spatial_filter_factor(d["W_zero_sparse"], 0.5)(
            d["X_zero"] @ d["params_true"]["beta_zero"]
        )
        np.testing.assert_allclose(d["eta_zero"], expected, atol=1e-10)

        f = dgp.simulate_sar_zinb_flow(
            n=6,
            T=2,
            rho_d_zero=0.4,
            rho_o_zero=0.3,
            target_pi=0.6,
            seed=3,
            separable=True,
        )
        W = _graph_to_csr(f["G"]).toarray()
        eye = np.eye(W.shape[0])
        A = np.kron(eye - 0.3 * W, eye - 0.4 * W)
        Xt = f["X"].reshape(2, A.shape[0], -1)
        expected = np.concatenate([np.linalg.solve(A, x @ f["beta_zero"]) for x in Xt])
        np.testing.assert_allclose(f["eta_zero"], expected, atol=1e-10)

    @pytest.mark.slow
    @pytest.mark.requires_jax
    def test_jax_alpha_support_matches_numpy(self):
        """The JAX α slice once stopped at e⁴ ≈ 55; near-Poisson data needs more."""
        rng = np.random.default_rng(5)
        d = dgp.simulate_sar_zinb(n_side=15, seed=5, alpha=400.0, rng=rng, latent=False)
        m = SARZINB(
            y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False
        )
        idata = m.fit(draws=600, tune=600, chains=2, progressbar=False, backend="jax")
        assert float(idata.posterior["alpha"].max()) > 60.0


# ---------------------------------------------------------------------------
# SARZINB
# ---------------------------------------------------------------------------


class TestSARZINB:
    @pytest.mark.parametrize(
        "kw",
        [
            dict(backend="numpy", n_jobs=1),
            pytest.param(dict(backend="jax"), marks=pytest.mark.requires_jax),
            dict(sampler="nuts"),
        ],
    )
    def test_alpha_fixed_on_every_sampler(self, kw):
        d = _xs()
        m = SARZINB(
            y=d["y"],
            X=d["X"],
            X_zero=d["X_zero"],
            W=d["W_graph"],
            priors={"alpha_fixed": A},
            latent=False,
        )
        assert np.allclose(m.fit(**QUICK, **kw).posterior["alpha"].values, A)

    def test_nuts_model(self):
        d = _xs()
        m = SARZINB(
            y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False
        )
        model = m._build_pymc_model()
        assert {"rho_zero", "beta_zero", "rho", "beta", "alpha", "obs"} <= set(
            model.named_vars
        )

    def test_selection_names_and_formula(self):
        d = _xs()
        Zdf = pd.DataFrame(d["X_zero"], columns=["Intercept", "zq"])
        m = SARZINB(y=d["y"], X=d["X"], X_zero=Zdf, W=d["W_graph"], latent=False)
        assert m._sel_feature_names == ["Intercept", "zq"]
        frame = pd.DataFrame({"y": d["y"], "x": d["X"][:, 1], "zq": d["X_zero"][:, 1]})
        m2 = SARZINB(
            "y ~ x", data=frame, W=d["W_graph"], formula_zero="~ zq", latent=False
        )
        assert m2._sel_feature_names == ["Intercept", "zq"]
        np.testing.assert_allclose(m2._Z, d["X_zero"])
        with pytest.raises(ValueError, match="not both"):
            SARZINB(
                "y ~ x",
                data=frame,
                W=d["W_graph"],
                X_zero=d["X_zero"],
                formula_zero="~ zq",
                latent=False,
            )

    def test_posterior_summaries(self):
        d = _xs()
        m = SARZINB(
            y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False
        )
        m.fit(backend="numpy", n_jobs=1, **QUICK)
        n = d["y"].size
        pp = m.posterior_predictive(n_draws=4, random_seed=0)
        assert pp.shape == (4, n) and np.all(pp >= 0)
        pi = m.activation_probabilities(draws=5)
        assert pi.shape == (n,) and np.all((pi > 0) & (pi < 1))
        za = m.zero_attribution(draws=5)
        n0 = int(np.sum(d["y"] == 0))
        assert za["structural_prob"].shape == (n0,)
        np.testing.assert_allclose(za["structural_prob"] + za["sampling_prob"], 1.0)
        assert m.impacts(equation="zero").shape[0] == 1


# ---------------------------------------------------------------------------
# ZINB panels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [SARZINB, ZINB])
@pytest.mark.parametrize("effects", [0, 1, 2, 3])
@pytest.mark.parametrize("sampler", ["gibbs", "nuts"])
def test_zinb_panel_api(cls, effects, sampler):
    d = _panel()
    m = cls(
        latent=False,
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_sparse"],
        N=25,
        T=3,
        **effects_kwargs(effects, treatment="random"),
    )
    kw = dict(QUICK, sampler=sampler)
    if sampler == "gibbs":
        kw["n_jobs"] = 1
    post = m.fit(**kw).posterior
    assert ("unit_effect" in post) == (effects in (1, 3))
    assert ("time_effect" in post) == (effects in (2, 3))
    assert ("rho_zero" in post) == (cls is SARZINB)
    assert post["beta_zero"].shape[-1] == 2
    assert m.posterior_predictive(n_draws=2, random_seed=0).shape == (2, 75)
    assert m.impacts().shape[0] == 1
    assert m.impacts(equation="zero").shape[0] == 1


def test_zinb_panel_registry_and_storage():
    from neighbayes.samplers._registry import resolve

    assert resolve("zinb", "panel") is not None
    d = _panel()
    m = SARZINB(
        unit_effects="random",
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_sparse"],
        N=25,
        T=3,
        priors={"alpha_fixed": A},
        latent=False,
    )
    idata = m.fit(store_effects=False, thin=2, n_jobs=1, **QUICK)
    assert idata.posterior["beta"].shape[1] == QUICK["draws"] // 2
    assert idata["unit_effect_summary"]["mean"].shape == (25,)
    assert np.allclose(idata.posterior["alpha"].values, A)
    assert np.all(np.isfinite(m.zero_attribution(draws=3)["structural_prob"]))


# ---------------------------------------------------------------------------
# Flow ZINB
# ---------------------------------------------------------------------------


def _flow_model(cls, d, **kw):
    if cls is sar_zinb_flow:
        return cls(d["y_vec"], d["X"], d["G"], col_names=d["col_names"], **kw)
    return cls(d["y"], d["X"], d["G"], T=3, col_names=d["col_names"], **kw)


@pytest.mark.parametrize(
    "backend",
    ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax), "nuts"],
)
def test_flow_zinb_cross_section(backend):
    d = _flow()
    m = _flow_model(sar_zinb_flow, d, priors={"alpha_fixed": A})
    kw = (
        dict(QUICK, sampler="nuts")
        if backend == "nuts"
        else dict(QUICK, backend=backend, n_jobs=1)
    )
    post = m.fit(**kw).posterior
    assert {
        "rho_d_zero",
        "rho_o_zero",
        "rho_w_zero",
        "rho_d",
        "rho_o",
        "beta_zero",
    } <= set(post.data_vars)
    assert np.allclose(post["alpha"].values, A)
    assert m.posterior_predictive(n_draws=2, random_seed=0).shape == (2, 16)
    assert m.impacts().shape[0] > 0
    assert m.impacts(equation="zero").shape[0] > 0


@pytest.mark.parametrize("effects", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_flow_zinb_panel(effects, backend):
    d = _flow(
        T=3,
        pair_effects="random",
        pair_effect_sd=0.4,
        time_effects=True,
        time_effect_sd=0.3,
    )
    X = np.column_stack([d["X"], np.random.default_rng(0).normal(size=d["X"].shape[0])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARZINBFlow(
            d["y"],
            X,
            d["G"],
            separable=True,
            T=3,
            col_names=list(d["col_names"]) + ["z"],
            **effects_kwargs(effects, "pair_effects", "random"),
        )
        post = m.fit(backend=backend, n_jobs=1, **QUICK).posterior
    assert ("pair_effect" in post) == (effects in (1, 3))
    assert ("pair_effect_sd" in post) == (effects in (1, 3))
    assert ("time_effect" in post) == (effects in (2, 3))
    assert m.zero_attribution(draws=3)["structural_prob"].size == int(
        np.sum(d["y"] == 0)
    )


def test_flow_zinb_guards():
    d = _flow()
    with pytest.raises(NotImplementedError, match="only in a panel"):
        _flow_model(sar_zinb_flow, d, effects=1)
    Z = d["X"][:, :3]
    m = _flow_model(sar_zinb_flow, d, X_zero=Z)
    m.fit(n_jobs=1, **QUICK)
    with pytest.raises(NotImplementedError, match="X_zero=None"):
        m.impacts(equation="zero")


# ---------------------------------------------------------------------------
# Slow: exactness
# ---------------------------------------------------------------------------


@pytest.mark.validation
@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
@pytest.mark.parametrize("alpha_fixed", [None, 15.0])
def test_sarzinb_gibbs_matches_nuts(backend, alpha_fixed):
    d = dgp.simulate_sar_zinb(n_side=14, seed=3, rho=0.4, rho_zero=0.3, latent=False)
    priors = None if alpha_fixed is None else {"alpha_fixed": alpha_fixed}
    m = SARZINB(
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_graph"],
        priors=priors,
        latent=False,
    )
    g = m.fit(
        draws=3000, tune=1000, chains=4, progressbar=False, random_seed=1,
        backend=backend, n_jobs=4,
    ).posterior  # fmt: skip
    n = m.fit(
        sampler="nuts", draws=1500, tune=1500, chains=4, progressbar=False,
        random_seed=2,
    ).posterior  # fmt: skip
    for var in ("rho", "rho_zero", "beta", "beta_zero", "alpha"):
        if var == "alpha" and alpha_fixed is not None:
            continue
        _agree(g, n, var)


@pytest.mark.validation
def test_generic_kernel_matches_sarzinb():
    from neighbayes.samplers.count_panel import CountPanelFE
    from neighbayes.samplers.count_panel._filters import SARFilter
    from neighbayes.samplers.zinb._generic import ZINBPriors, run_chain

    d = dgp.simulate_sar_zinb(n_side=14, seed=3, rho=0.4, rho_zero=0.3, latent=False)
    m = SARZINB(y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=False)
    ref = m.fit(
        draws=3000, tune=1000, chains=4, progressbar=False, random_seed=1, n_jobs=4
    ).posterior
    pv = m._zinb_priors()
    pri = ZINBPriors(
        gamma_mu=pv.gamma_mu,
        gamma_sigma=pv.gamma_sigma,
        theta_mu=pv.beta_mu,
        theta_sigma=pv.beta_sigma,
    )
    W = m._W_sparse
    outs = [
        run_chain(
            m._y,
            m._X,
            m._Z,
            SARFilter(W, 1, pv.rho_lower, pv.rho_upper),
            SARFilter(W, 1, pv.lam_lower, pv.lam_upper),
            CountPanelFE(),
            pri,
            3000,
            1000,
            rng=np.random.default_rng(s),
        )  # fmt: skip
        for s in range(4)
    ]
    for var in ("rho", "rho_zero", "beta", "beta_zero", "alpha"):
        x = np.concatenate([o[var] for o in outs])
        r = ref[var].values.reshape(-1, *ref[var].shape[2:])
        assert np.all(np.abs(x.mean(0) - r.mean(0)) < 0.2 * r.std(0)), var


@pytest.mark.validation
def test_zinb_panel_gibbs_matches_nuts():
    d = dgp.simulate_sar_zinb(N=49, T=4, n_side=7, seed=2, fe_x_corr=0.5, unit_effects="random", unit_effect_sd=0.6, time_effects=True, time_effect_sd=0.3, latent=False)  # fmt: skip
    m = SARZINB(
        unit_effects="random",
        time_effects=True,
        y=d["y"],
        X=d["X"],
        X_zero=d["X_zero"],
        W=d["W_sparse"],
        N=49,
        T=4,
        latent=False,
    )
    g = m.fit(
        draws=4000, tune=1000, chains=4, progressbar=False, random_seed=1, n_jobs=4
    ).posterior
    n = m.fit(
        sampler="nuts", draws=1500, tune=1500, chains=4, progressbar=False,
        random_seed=2, target_accept=0.95,
    ).posterior  # fmt: skip
    for var in ("rho", "rho_zero", "beta", "beta_zero", "time_effect", "alpha"):
        _agree(g, n, var)


@pytest.mark.slow
@pytest.mark.requires_jax
def test_flow_zinb_panel_pair_effects_identify_selection():
    """With pair effects a pair's other weeks pin its count distribution.

    On a sparse flow cross-section the selection equation is not identified (NB
    with a smaller α explains the zeros; λ's posterior is its prior, and NUTS
    diverges).  The panel with pair effects recovers it, and the chain mixes.
    """
    import arviz as az

    n, T = 20, 8
    d = dgp.simulate_sar_zinb_flow(n=n, T=T, seed=8, beta_d=[0.4, 0.4], beta_o=[0.4, 0.4], gamma_dist=-0.4, alpha=3.0, rho_d_zero=0.3, rho_o_zero=0.2, target_pi=0.7, separable=True, pair_effects="random", pair_effect_sd=1.5, time_effects=True, time_effect_sd=0.3)  # fmt: skip
    names = d["col_names"]
    idx = [names.index(c) for c in ("intercept", "dest_x0", "orig_x0", "log_distance")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = SARZINBFlow(
            d["y"],
            d["X"],
            d["G"],
            separable=True,
            pair_effects="random",
            time_effects=True,
            T=T,
            col_names=names,
            X_zero=d["X"][:, idx],
        )
    post = m.fit(
        draws=3000, tune=1000, chains=4, progressbar=False, random_seed=1,
        backend="jax",
    ).posterior  # fmt: skip
    truth = {"rho_d_zero": 0.3, "rho_o_zero": 0.2, "alpha": 3.0}
    for var, value in truth.items():
        x = post[var].values
        assert abs(x.mean() - value) < 2.5 * x.std(), var
        assert float(az.rhat(x)) < 1.05, var
    g = post["beta_zero"].values
    for j, value in enumerate(d["beta_zero"][idx]):
        assert abs(g[..., j].mean() - value) < 2.5 * g[..., j].std(), j
        assert float(az.rhat(g[..., j])) < 1.05, j


@pytest.mark.validation
@pytest.mark.requires_jax
def test_flow_zinb_jax_matches_numpy():
    import arviz as az

    # Strong pair effects and a selection equation of the informative columns
    # only: with weaker ones the selection half is barely identified, its chains
    # wander, and an ESS too noisy to trust sets the comparison's error.
    n, T = 16, 8
    d = dgp.simulate_sar_zinb_flow(n=n, T=T, seed=8, beta_d=[0.4, 0.4], beta_o=[0.4, 0.4], gamma_dist=-0.4, alpha=3.0, target_pi=0.7, separable=True, pair_effects="random", pair_effect_sd=1.5, time_effects=True, time_effect_sd=0.3)  # fmt: skip
    names = d["col_names"]
    idx = [names.index(c) for c in ("intercept", "dest_x0", "orig_x0", "log_distance")]
    m = SARZINBFlow(
        d["y"],
        d["X"],
        d["G"],
        separable=True,
        pair_effects="random",
        time_effects=True,
        T=T,
        col_names=names,
        X_zero=d["X"][:, idx],
    )
    fit = dict(draws=3000, tune=1000, chains=4, progressbar=False)
    a = m.fit(backend="numpy", random_seed=1, n_jobs=4, **fit).posterior
    b = m.fit(backend="jax", random_seed=2, **fit).posterior
    for p in (a, b):
        for j in range(len(idx)):  # the slowest block; ~450-600 on these data
            assert float(az.ess(p["beta_zero"].values[..., j])) > 200, j
    for var in ("rho_d", "rho_o", "beta", "time_effect", "alpha", "pair_effect_sd",
                "rho_d_zero", "rho_o_zero", "beta_zero"):  # fmt: skip
        _agree_mc(b, a, var)
