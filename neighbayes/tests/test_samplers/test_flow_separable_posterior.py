"""The separable NB flow sampler must match an independent reference posterior.

The production sampler slices the exact NB2 likelihood
(:mod:`neighbayes.samplers.negbin_reduced._flow_exact`); the reference is the
Pólya–Gamma chain of :mod:`neighbayes.samplers.count_panel` with the separable
filter.  The two share only the α step, so their agreement on the posterior means and SDs of ρ, on both
backends, for the cross-section and a panel, checks each.  (A sampler that once
reused a ρ Krylov basis across sweeps got the means right and the SDs 10–20%
too wide.)
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from neighbayes.dgp import simulate_sar_negbin_flow
from neighbayes.models import SARNegBinFlow

N_REGIONS = 25
DRAWS, TUNE, CHAINS = 4000, 800, 4


@pytest.fixture(scope="module")
def data():
    return simulate_sar_negbin_flow(
        n=N_REGIONS, rho_d=0.35, rho_o=0.25, seed=3, separable=True
    )


def _model(data):
    y = data["y_vec"] if "y_vec" in data else data["y"]
    return SARNegBinFlow(
        y, data["X"], data["G"], separable=True, col_names=data["col_names"]
    )


def _pg_reference(m):
    """The Pólya–Gamma reference, under the model's own priors."""
    post = m._fit_negbin_gibbs(
        draws=DRAWS, tune=TUNE, chains=CHAINS, random_seed=1000, progressbar=False
    ).posterior
    return {name: post[name].values.ravel() for name in ("rho_d", "rho_o")}


def _assert_matches(idata, reference):
    for name in ("rho_d", "rho_o"):
        got = idata.posterior[name].values.ravel()
        ref = reference[name]
        ess = float(az.ess(idata, var_names=[name])[name])
        assert ess > 1000, f"{name} ESS {ess:.0f}: sampler is not mixing"
        # SE of a mean is sd/√ESS; allow 5 SE across both runs.
        np.testing.assert_allclose(got.mean(), ref.mean(), atol=5 * ref.std() / 30)
        np.testing.assert_allclose(got.std(), ref.std(), rtol=0.08)


@pytest.fixture(scope="module")
def reference(data):
    return _pg_reference(_model(data))


PANEL_N, PANEL_T = 20, 4


@pytest.fixture(scope="module")
def panel_model():
    d = simulate_sar_negbin_flow(
        n=PANEL_N, T=PANEL_T, rho_d=0.35, rho_o=0.25, seed=5, separable=True
    )
    return SARNegBinFlow(
        d["y"], d["X"], d["G"], separable=True, T=PANEL_T, col_names=d["col_names"]
    )


@pytest.fixture(scope="module")
def panel_reference(panel_model):
    return _pg_reference(panel_model)


BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]


@pytest.mark.validation
@pytest.mark.parametrize("backend", BACKENDS)
def test_separable_posterior_matches_pg_reference(data, reference, backend):
    idata = _model(data).fit(
        draws=DRAWS,
        tune=TUNE,
        chains=CHAINS,
        random_seed=11,
        progressbar=False,
        backend=backend,
    )
    _assert_matches(idata, reference)


@pytest.mark.validation
@pytest.mark.parametrize("backend", BACKENDS)
def test_separable_panel_posterior_matches_pg_reference(
    panel_model, panel_reference, backend
):
    idata = panel_model.fit(
        draws=DRAWS,
        tune=TUNE,
        chains=CHAINS,
        random_seed=11,
        progressbar=False,
        backend=backend,
    )
    _assert_matches(idata, panel_reference)
