"""The NumPy Kolmogorov-scale sampler of the latent logit."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy import integrate, stats

from neighbayes.samplers._utils._kolmogorov import ks_scale_sample

# The reference is built from scipy's Kolmogorov distribution (kstwobign), not
# from the series the sampler evaluates.
_GRID = np.linspace(1e-3, 40.0, 400_001)
_EPS = [0.0, 5e-5, 0.3, 1.5, 4.0, 12.0]  # the first two take the chi^2 proposal


def _prior_scale_pdf(lam):
    """The density of lambda = 2K, K Kolmogorov distributed."""
    return 0.5 * stats.kstwobign.pdf(0.5 * lam)


def _posterior_cdf(eps):
    """The CDF of lambda given eps, with eps | lambda ~ N(0, lambda^2)."""
    dens = stats.norm.pdf(eps, scale=_GRID) * _prior_scale_pdf(_GRID)
    cdf = integrate.cumulative_trapezoid(dens, _GRID, initial=0.0)
    return lambda x: np.interp(x, _GRID, cdf / cdf[-1])


@pytest.mark.parametrize("eps", _EPS)
def test_the_reference_mixture_is_the_logistic(eps):
    mix = integrate.trapezoid(
        stats.norm.pdf(eps, scale=_GRID) * _prior_scale_pdf(_GRID), _GRID
    )
    assert mix == pytest.approx(stats.logistic.pdf(eps), rel=1e-6)


@pytest.mark.parametrize("eps", _EPS)
def test_scales_follow_their_conditional(eps):
    draws = ks_scale_sample(np.full(20_000, eps), np.random.default_rng(20261214))
    assert stats.kstest(draws, _posterior_cdf(eps)).pvalue > 1e-3


def test_draws_follow_the_generator():
    u = np.linspace(-3.0, 3.0, 50)
    first = ks_scale_sample(u, np.random.default_rng(1))
    np.testing.assert_array_equal(first, ks_scale_sample(u, np.random.default_rng(1)))
    np.testing.assert_array_equal(first, ks_scale_sample(-u, np.random.default_rng(1)))
    rng = np.random.default_rng(1)
    assert not np.array_equal(ks_scale_sample(u, rng), ks_scale_sample(u, rng))


def test_shape_nan_and_a_huge_disturbance():
    out = ks_scale_sample(
        np.array([[0.5, np.nan], [1e101, -2.0]]), np.random.default_rng(0)
    )
    assert out.shape == (2, 2)
    assert np.isnan(out[0, 1])
    assert out[1, 0] == np.sqrt(1e101)
    assert out[0, 0] > 0 and out[1, 1] > 0


def test_the_numpy_latent_logit_needs_no_augax(monkeypatch):
    import libpysal

    from neighbayes._backends.sampler_helpers import _has_module
    from neighbayes.dgp.nonlinear import simulate_sar_logit
    from neighbayes.models import SARLogit

    # The probe caches its answer for the process: ask before blocking augax, or
    # every later JAX test here is told it is missing.
    _has_module("augax")
    monkeypatch.setitem(sys.modules, "augax", None)  # importing augax now raises
    gdf = simulate_sar_logit(n_side=8, seed=3, create_gdf=True)
    G = libpysal.graph.Graph.build_contiguity(gdf).transform("r")
    covariates = [c for c in gdf.columns if c.startswith("X_") and c != "X_0"]
    model = SARLogit(formula="y ~ " + " + ".join(covariates), W=G, data=gdf)
    # n_jobs=1 keeps the chain in this process, where augax is blocked.
    idata = model.fit(
        draws=20,
        tune=20,
        chains=1,
        n_jobs=1,
        backend="numpy",
        progressbar=False,
        random_seed=0,
    )
    assert np.all(np.isfinite(idata.posterior["rho"].values))
