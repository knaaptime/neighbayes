"""The random effects' scale prior: half-t on both backends, non-centered NUTS.

``unit_effect_sd`` gets a half-t prior (half-Cauchy by default) scaled to
``sd(y)``.  NUTS samples it directly; the Gibbs sampler's Metropolis step and
slice read its density.  These tests pin the two to one posterior.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.models import SAR
from neighbayes.tests.helpers import (
    PANEL_N,
    PANEL_T,
    W_to_graph,
    make_line_W,
    make_panel_sar_data,
)


def test_old_half_normal_key_is_rejected():
    """``sigma_alpha_sigma`` named a half-normal scale; it must not be reused."""
    W = make_line_W(PANEL_N)
    y, X, _ = make_panel_sar_data(
        np.random.default_rng(0), W, PANEL_N, PANEL_T, rho=0.3
    )
    with pytest.raises(TypeError, match="sigma_alpha_sigma"):
        SAR(
            unit_effects="random",
            y=y,
            X=X,
            W=W_to_graph(W),
            N=PANEL_N,
            T=PANEL_T,
            priors={"sigma_alpha_sigma": 10.0},
        )


@pytest.mark.parametrize("effects", ["random", "spatial", "double"])
def test_sigma2_scale_leaves_out_the_unit_effects(effects):
    """The default scale is ``Multilevel``'s: the variance of ``y`` within units."""
    W = make_line_W(PANEL_N)
    y, X, _ = make_panel_sar_data(
        np.random.default_rng(0), W, PANEL_N, PANEL_T, rho=0.3, sigma_alpha=3.0
    )

    def scale(**kw):
        model = SAR(y=y, X=X, W=W_to_graph(W), N=PANEL_N, T=PANEL_T, **kw)
        return model._random_block()[1].sigma2_beta

    within = y.reshape(PANEL_T, PANEL_N).var(axis=0, ddof=1).mean()
    assert scale(unit_effects=effects) == pytest.approx(within)
    assert within < np.var(y)
    assert scale(unit_effects=effects, priors={"sigma2_beta": 2.5}) == 2.5


@pytest.mark.validation
def test_nuts_and_gibbs_share_the_posterior():
    """Non-centered NUTS and conjugate Gibbs agree on the SAR-RE posterior."""
    import arviz as az

    N, T = 30, 6
    W = make_line_W(N)
    y, X, _ = make_panel_sar_data(
        np.random.default_rng(4), W, N, T, rho=0.4, sigma_alpha=0.5
    )
    kw = dict(draws=3000, tune=1500, chains=4, random_seed=7, progressbar=False)
    fits = {
        sampler: SAR(unit_effects="random", y=y, X=X, W=W_to_graph(W), N=N, T=T).fit(
            sampler=sampler, **kw
        )
        for sampler in ("nuts", "gibbs")
    }
    nuts, gibbs = fits["nuts"], fits["gibbs"]
    assert int(nuts.sample_stats["diverging"].sum()) == 0
    for name in ("unit_effect_sd", "rho", "beta"):
        a = nuts.posterior[name].values.reshape(4 * 3000, -1)
        b = gibbs.posterior[name].values.reshape(a.shape)
        ess = min(
            float(np.min(np.asarray(az.ess(fit.posterior[name]))))
            for fit in (nuts, gibbs)
        )
        # Five combined Monte Carlo standard errors on the mean.
        se = np.sqrt(a.var(0) / ess + b.var(0) / ess)
        np.testing.assert_array_less(np.abs(a.mean(0) - b.mean(0)), 5 * se)
        np.testing.assert_allclose(a.std(0), b.std(0), rtol=0.1)
