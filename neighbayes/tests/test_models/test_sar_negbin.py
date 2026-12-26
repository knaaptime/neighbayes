"""``SARNegBin``: data checks, and the reduced-form panel's NUTS model.

``SARNegBin(latent=False)`` is a panel whose log means are
``(I - rho W)^{-1} X beta`` in each period.  ``test_latent_negbin.py`` has the
latent model, ``test_count_panel_fe.py`` the panels' Gibbs sampler.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neighbayes import dgp
from neighbayes.models import SARNegBin
from neighbayes.tests.helpers import W_to_graph, make_line_W


def _reduced_panel(n_side=4, T=2, **kw):
    d = dgp.simulate_sar_negbin(n_side=n_side, T=T, rho=0.4, latent=False, **kw)
    return SARNegBin(y=d["y"], X=d["X"], W=d["W_graph"], N=n_side**2, T=T, latent=False)


def test_rejects_counts_that_are_not_counts():
    X = np.column_stack([np.ones(4), np.arange(4)])
    W = W_to_graph(make_line_W(4))
    with pytest.raises(ValueError, match="integer-valued"):
        SARNegBin(y=np.array([0.0, 1.2, 2.0, 1.0]), X=X, W=W)
    with pytest.raises(ValueError, match="non-negative"):
        SARNegBin(y=np.array([0.0, 1.0, -1.0, 2.0]), X=X, W=W)


def test_robust_is_unsupported():
    X, W = np.ones((4, 1)), W_to_graph(make_line_W(4))
    with pytest.raises((NotImplementedError, TypeError), match="robust"):
        SARNegBin(y=np.arange(4.0), X=X, W=W, robust=True)


def test_rejects_an_unknown_sampler():
    X, W = np.ones((4, 1)), W_to_graph(make_line_W(4))
    with pytest.raises(ValueError, match="sampler must be"):
        SARNegBin(y=np.arange(4.0), X=X, W=W).fit(draws=10, tune=10, sampler="hmc")


def test_reduced_model_has_no_jacobian():
    """``y`` is not transformed, so ``log|I - rho W|`` has no place in the density:
    including it biases rho toward zero."""
    names = set(_reduced_panel(seed=1)._build_pymc_model().named_vars)
    assert {"rho", "beta", "alpha"} <= names
    assert not {"jacobian", "sigma", "sigma2", "z"} & names


def test_reduced_model_uses_the_resolved_beta_prior():
    """NUTS takes the same data-scaled prior as the Gibbs sampler."""
    model = _reduced_panel(n_side=8, seed=1)
    mu, cov = model._resolved_beta_cov(link="log")
    beta = model._build_pymc_model().named_vars["beta"]
    np.testing.assert_allclose(
        np.broadcast_to(beta.owner.inputs[-2].eval(), mu.shape), mu
    )
    np.testing.assert_allclose(beta.owner.inputs[-1].eval(), cov, rtol=1e-8)


def test_reduced_logp_and_gradient_through_the_sparse_solve(monkeypatch):
    monkeypatch.setenv("NEIGHBAYES_KRON_DENSE_MAX", "0")  # as at large n
    model = _reduced_panel(seed=2)._build_pymc_model()
    point = model.initial_point()
    assert np.isfinite(model.compile_logp()(point))
    assert np.all(np.isfinite(model.compile_dlogp()(point)))


@pytest.mark.requires_jax
def test_reduced_logp_and_gradient_agree_under_jax(monkeypatch):
    """The JAX dispatch of the sparse SAR solve gives PyTensor's value and gradient."""
    pytest.importorskip("jax")
    pytest.importorskip("sparsax")
    from neighbayes._jax_dispatch import _select_jax_sar_solver, register_jax_dispatch

    monkeypatch.setenv("NEIGHBAYES_JAX_SAR_SOLVER", "sparsax")
    monkeypatch.setenv("NEIGHBAYES_JAX_SPARSE_STRICT", "1")
    caches = (_select_jax_sar_solver, register_jax_dispatch)
    for cache in caches:
        cache.cache_clear()
    register_jax_dispatch()
    try:
        model = _reduced_panel(seed=2)._build_pymc_model()
        point = model.initial_point()
        point["rho_interval__"] = np.array(0.4)
        for compiled in (model.compile_logp, model.compile_dlogp):
            np.testing.assert_allclose(
                compiled(mode="JAX")(point), compiled()(point), rtol=1e-6
            )
    finally:
        for cache in caches:
            cache.cache_clear()


def test_pg_information_ratio_grows_as_alpha_leaves_the_counts_scale():
    """Near one when alpha is near the mean; large far above or below it."""
    from neighbayes.samplers.negbin_reduced._core import pg_information_ratio

    rng = np.random.default_rng(0)
    mu = 5.0
    eta = np.full(20_000, np.log(mu))

    def ratio(alpha):
        y = rng.negative_binomial(alpha, alpha / (alpha + mu), size=eta.size)
        return pg_information_ratio(y, eta, alpha)

    assert 0.5 < ratio(mu) < 2.0
    assert ratio(0.01) > 10.0
    assert ratio(1000.0) > 10.0


@pytest.mark.parametrize("alpha, warns", [(0.02, True), (3.0, False)])
def test_warns_when_the_pg_augmentation_is_tight(alpha, warns):
    model = _reduced_panel(n_side=8, seed=5, alpha=alpha)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(draws=30, tune=60, chains=2, progressbar=False, random_seed=0)
    hit = any("Pólya–Gamma augmentation carries" in str(w.message) for w in caught)
    assert hit == warns
