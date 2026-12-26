"""The NB models' data checks, NegBin's NUTS prior and the Pólya–Gamma warning.

``test_spatial_negbin.py`` has ``SARNegBin``'s sampler, ``test_count_panel_fe.py``
the panels'.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neighbayes import dgp
from neighbayes.models import NegBin, SARNegBin
from neighbayes.tests.helpers import W_to_graph, make_line_W


def _panel(n_side=4, T=2, **kw):
    d = dgp.simulate_negbin(n_side=n_side, T=T, **kw)
    return NegBin(y=d["y"], X=d["X"], W=d["W_graph"], N=n_side**2, T=T)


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


def test_nuts_uses_the_resolved_beta_prior():
    """NUTS takes the same data-scaled prior as the Gibbs sampler."""
    model = _panel(n_side=8, seed=1)
    mu, cov = model._resolved_beta_cov(link="log")
    beta = model._build_pymc_model().named_vars["beta"]
    np.testing.assert_allclose(
        np.broadcast_to(beta.owner.inputs[-2].eval(), mu.shape), mu
    )
    np.testing.assert_allclose(beta.owner.inputs[-1].eval(), cov, rtol=1e-8)


def test_pg_information_ratio_grows_as_alpha_leaves_the_counts_scale():
    """Near one when alpha is near the mean; large far above or below it."""
    from neighbayes.samplers.polya_gamma._negbin import pg_information_ratio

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
    model = _panel(n_side=8, seed=5, alpha=alpha, beta=np.array([2.0, 0.6]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(draws=30, tune=60, chains=2, progressbar=False, random_seed=0)
    hit = any("Pólya–Gamma augmentation carries" in str(w.message) for w in caught)
    assert hit == warns
