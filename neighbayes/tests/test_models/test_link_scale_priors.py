"""Gelman et al. (2008) default priors on each family's link scale.

The default ``beta`` prior is the paper's, in its Normal form: inputs centred,
a numeric input's coefficient at scale 2.5u/(2 sd(x)), a binary input's at
2.5u/|b - a|, and the centred intercept (the linear predictor at average
inputs) at scale 10u, with u = 2 sd(y) for an identity link, 1 for log and
logit links and 1/1.6 for probit.  On the design's own coefficients the prior
is therefore correlated: the intercept at zero inputs carries each input's
mean.  The Tobit models used fixed-scale priors and a proper prior on the
censored gap, a second density on data the regression already describes.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.models import SARNegBinFlow
from neighbayes.models._base._shared import (
    gelman_default_beta_cov,
    gelman_default_beta_prior,
)
from neighbayes.tests.helpers import flow_form

sar_negbin_separable = flow_form(SARNegBinFlow, separable=True)


def _design(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(2.0, 3.0, n)
    return np.column_stack([np.ones(n), x]), ["intercept", "x"], x


@pytest.mark.parametrize(
    "link, unit",
    [("log", 1.0), ("logit", 1.0), ("probit", 1 / 1.6), ("identity", None)],
)
def test_link_scale_defaults(link, unit):
    """The centred intercept has scale 10u and no prior correlation with the
    slope; the slope has scale 2.5u/(2 sd(x)); the marginals are what
    ``gelman_default_beta_prior`` returns."""
    X, names, x = _design()
    rng = np.random.default_rng(1)
    if link == "log":
        y = rng.poisson(40.0, 400)
    elif link == "identity":
        y = rng.normal(5.0, 3.0, 400)
    else:
        y = rng.binomial(1, 0.3, 400)
    u = 2.0 * y.std() if link == "identity" else unit
    mu, cov = gelman_default_beta_cov(y, X, names, link=link)
    np.testing.assert_allclose(mu, [y.mean() if link == "identity" else 0.0, 0.0])
    t = np.array([1.0, x.mean()])  # theta0 = beta0 + xbar beta1
    np.testing.assert_allclose(t @ cov @ t, (10.0 * u) ** 2)
    np.testing.assert_allclose(cov[1] @ t, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(cov[1, 1]), 2.5 * u / (2.0 * x.std()))
    np.testing.assert_allclose(
        gelman_default_beta_prior(y, X, names, link=link)[1], np.sqrt(np.diag(cov))
    )


def test_binary_input_scale_and_no_intercept():
    """A binary input's scale is 2.5u over the gap between its two values;
    without an intercept nothing is centred and the covariance is diagonal."""
    rng = np.random.default_rng(3)
    b = 2.0 * rng.binomial(1, 0.3, 400)
    x = rng.normal(2.0, 3.0, 400)
    y = rng.binomial(1, 0.4, 400)
    _, cov = gelman_default_beta_cov(
        y, np.column_stack([b, x]), ["b", "x"], link="logit"
    )
    np.testing.assert_allclose(
        np.sqrt(np.diag(cov)), [2.5 / 2.0, 2.5 / (2.0 * x.std())]
    )
    np.testing.assert_allclose(cov[0, 1], 0.0)


def test_log_link_is_free_of_the_count_scale():
    """The log-link prior does not depend on the counts at all."""
    X, names, _ = _design()
    y = np.random.default_rng(2).poisson(5.0, 400) + 1
    mu1, cov1 = gelman_default_beta_cov(y, X, names, link="log")
    mu2, cov2 = gelman_default_beta_cov(1000 * y, X, names, link="log")
    np.testing.assert_allclose(cov1, cov2)
    np.testing.assert_allclose(mu1, mu2)


def test_unknown_link_raises():
    X, names, _ = _design()
    with pytest.raises(ValueError, match="link"):
        gelman_default_beta_prior(np.ones(400), X, names, link="cloglog")


# -- Tobit -------------------------------------------------------------------


def _tobit(scale=1.0, seed=3):
    from neighbayes.dgp import simulate_sar_tobit

    return simulate_sar_tobit(
        n_side=12,
        rho=0.4,
        beta=np.array([0.5, 1.5]) * scale,
        sigma=scale,
        seed=seed,
    )


def test_tobit_priors_are_gaussian_and_gap_is_flat():
    from neighbayes.models import SARTobit

    d = _tobit()
    m = SARTobit(y=d["y"], X=d["X"], W=d["W_graph"])
    model = m._build_pymc_model()
    free = {v.name: v for v in model.free_RVs}
    assert "sigma2" in free and "sigma" in [v.name for v in model.deterministics]
    gap = free["y_cens_gap"]
    assert gap.owner.op.__class__.__name__.startswith("HalfFlat")
    mu, sd = m._resolved_beta_prior(m._X, list(m._model_coords()["coefficient"]))
    beta = model.named_vars["beta"]
    np.testing.assert_allclose(beta.owner.inputs[-1].eval(), sd)


@pytest.mark.slow
def test_tobit_estimates_are_free_of_the_scale_of_y():
    """A proper gap prior bent the fit once y outgrew its scale; a flat one does not."""
    from neighbayes.models import SARTobit

    fits = []
    for scale in (1.0, 50.0):
        d = _tobit(scale)
        post = (
            SARTobit(y=d["y"], X=d["X"], W=d["W_graph"])
            .fit(draws=600, tune=600, chains=2, random_seed=0, progressbar=False)
            .posterior
        )
        fits.append(
            np.r_[post["beta"].mean(("chain", "draw")).values, post["sigma"].mean()]
            / scale
        )
    np.testing.assert_allclose(fits[0], fits[1], atol=0.06)


# -- count flows -----------------------------------------------------------


def _nb_flow():
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(
        n=5, k=2, rho_d=0.1, rho_o=0.1, rho_w=0.0, alpha=5.0, seed=42
    )


def test_nb_flow_nuts_and_gibbs_resolve_the_same_priors(monkeypatch):
    import neighbayes.samplers.negbin_reduced._flow as nbf

    d = _nb_flow()
    m = SARNegBinFlow(
        d["y_vec"],
        d["X"],
        d["G"],
        separable=True,
        logdet_method="eigenvalue",
    )
    pv = m._flow_count_priors()
    gaps = [
        np.ptp(c) if np.unique(c).size == 2 else 2.0 * c.std() for c in m._X[:, 1:].T
    ]
    np.testing.assert_allclose(pv["beta_sigma"][1:], 2.5 / np.asarray(gaps))

    model = m._build_pymc_model()
    beta = model.named_vars["beta"]
    np.testing.assert_allclose(beta.owner.inputs[-1].eval(), pv["beta_sigma"])
    np.testing.assert_allclose(beta.owner.inputs[-2].eval(), pv["beta_mu"])

    captured = {}

    class _Stop(Exception):
        pass

    def _capture(**kw):
        captured.update(kw)
        raise _Stop

    monkeypatch.setattr(nbf, "FlowReducedGibbsPriors", _capture)
    with pytest.raises(_Stop):
        m.fit(sampler="gibbs", draws=5, tune=5, chains=1, progressbar=False)
    np.testing.assert_array_equal(captured["beta_sigma"], pv["beta_sigma"])
    np.testing.assert_array_equal(captured["beta_mu"], pv["beta_mu"])
    assert captured["alpha_sigma"] == pv["alpha_sigma"]
    assert captured["alpha_nu"] == pv["alpha_nu"]


def test_nb_flow_panel_alpha_matches_gibbs():
    """The panel NUTS build uses the half-t on alpha that the Gibbs path uses."""
    from neighbayes.dgp import simulate_sar_negbin_flow

    d = simulate_sar_negbin_flow(n=5, T=3, seed=1)
    m = SARNegBinFlow(
        separable=True, y=d["y"], W=d["G"], X=d["X"], T=3, col_names=d["col_names"]
    )
    alpha = m._build_pymc_model().named_vars["alpha"]
    assert "StudentT" in type(alpha.owner.op).__name__


def test_gaussian_nuts_gibbs_and_quadrature_share_the_full_prior(monkeypatch):
    """The Gaussian SAR's NUTS build, its Gibbs priors and its quadrature marginal
    likelihood all carry Gelman's full covariance, intercept correlated with slopes."""
    from neighbayes.dgp import simulate_sar
    from neighbayes.models import SAR

    d = simulate_sar(n_side=10, seed=3)
    m = SAR(y=d["y"], X=d["X"], W=d["W_graph"])
    pr = m._gaussian_priors(m._design_matrix(), m._design_names())
    cov = np.asarray(pr["beta_cov"])
    assert np.any(np.abs(cov[0, 1:]) > 0), (
        "the default prior should correlate the intercept"
    )
    beta = m._build_pymc_model().named_vars["beta"]
    np.testing.assert_allclose(beta.owner.inputs[-1].eval(), cov)

    import neighbayes.samplers.gaussian as gaussian_samplers

    captured = {}

    class _Stop(Exception):
        pass

    def _capture(**kw):
        captured.update(kw)
        raise _Stop

    monkeypatch.setattr(gaussian_samplers, "GaussianGibbsPriors", _capture)
    with pytest.raises(_Stop):
        m.fit(sampler="gibbs", draws=5, tune=5, chains=1, progressbar=False)
    np.testing.assert_allclose(captured["beta_cov"], cov)


def test_latent_negbin_gibbs_carries_the_full_prior():
    """The latent SAR NB's Gibbs priors carry the same full covariance."""
    from neighbayes.dgp import simulate_sar_negbin
    from neighbayes.models import SARNegBin

    d = simulate_sar_negbin(n_side=10, rho=0.3, seed=2)
    m = SARNegBin(y=d["y"], X=d["X"], W=d["W_graph"])
    X, names = m._latent_design
    priors = m._latent_priors(X, names)
    mu, cov = m._resolved_beta_cov(X, names, link="log")
    np.testing.assert_allclose(priors.beta_cov, cov)
    np.testing.assert_allclose(priors.beta_mu, mu)
