"""Tests for the flow Gibbs samplers.

Smoke tests use small n=5 grids. Recovery tests use n=8.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.models import SARNegBinFlow
from neighbayes.tests.helpers import flow_form

sar_negbin_separable = flow_form(SARNegBinFlow, separable=True)


# ---------------------------------------------------------------------------
# Model-level Gibbs integration tests
# ---------------------------------------------------------------------------


def _make_flow_data(n=5, k=2, seed=42):
    """Generate small NB flow dataset for testing."""
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(
        n=n, k=k, rho_d=0.1, rho_o=0.1, rho_w=0.0, alpha=5.0, seed=seed
    )


class TestNegativeBinomialFlowGibbs:
    """Tests for NegBinFlow.fit(sampler='gibbs')."""

    def test_gibbs_shapes(self):
        """Gibbs posterior has correct shapes."""
        from neighbayes.models import NegBinFlow

        data = _make_flow_data()
        model = NegBinFlow(data["y_vec"], data["X"], data["G"])
        draws, chains = 30, 2
        idata = model.fit(
            draws=draws,
            tune=20,
            chains=chains,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        assert idata.posterior["beta"].shape == (
            chains,
            draws,
            len(model._feature_names),
        )
        assert idata.posterior["alpha"].shape == (chains, draws)

    def test_gibbs_alpha_positive(self):
        """NB dispersion alpha should be positive."""
        from neighbayes.models import NegBinFlow

        data = _make_flow_data()
        model = NegBinFlow(data["y_vec"], data["X"], data["G"])
        idata = model.fit(
            draws=30,
            tune=30,
            chains=2,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        assert (idata.posterior["alpha"].values > 0).all()

    def test_nuts_still_works(self):
        """NUTS (default sampler) still works after adding Gibbs."""
        from neighbayes.models import NegBinFlow

        data = _make_flow_data()
        model = NegBinFlow(data["y_vec"], data["X"], data["G"])
        idata = model.fit(
            draws=20,
            tune=20,
            chains=2,
            random_seed=42,
            progressbar=False,
        )
        assert "beta" in idata.posterior
        assert "alpha" in idata.posterior


class TestNegativeBinomialSARFlowSeparableGibbs:
    """Tests for sar_negbin_separable.fit(sampler='gibbs')."""

    def test_gibbs_returns_inference_data(self):
        """Gibbs sampler returns valid InferenceData with spatial params."""

        data = _make_flow_data()
        model = SARNegBinFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            separable=True,
            logdet_method="eigenvalue",
        )
        idata = model.fit(
            draws=20,
            tune=20,
            chains=2,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        assert "beta" in idata.posterior
        assert "alpha" in idata.posterior
        assert "rho_d" in idata.posterior
        assert "rho_o" in idata.posterior
        assert "rho_w" in idata.posterior

    def test_gibbs_rho_w_deterministic(self):
        """rho_w = -rho_d * rho_o for separable model."""

        data = _make_flow_data()
        model = SARNegBinFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            separable=True,
            logdet_method="eigenvalue",
        )
        idata = model.fit(
            draws=30,
            tune=30,
            chains=2,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        rho_d = idata.posterior["rho_d"].values
        rho_o = idata.posterior["rho_o"].values
        rho_w = idata.posterior["rho_w"].values
        np.testing.assert_allclose(rho_w, -rho_d * rho_o, atol=1e-10)

    def test_gibbs_shapes(self):
        """Gibbs posterior has correct shapes for separable model."""

        data = _make_flow_data()
        model = SARNegBinFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            separable=True,
            logdet_method="eigenvalue",
        )
        draws, chains = 30, 2
        idata = model.fit(
            draws=draws,
            tune=20,
            chains=chains,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        k = len(model._feature_names)
        assert idata.posterior["beta"].shape == (chains, draws, k)
        assert idata.posterior["rho_d"].shape == (chains, draws)
        assert idata.posterior["rho_o"].shape == (chains, draws)
        assert idata.posterior["alpha"].shape == (chains, draws)


class TestNegativeBinomialSARFlowGibbs:
    """Tests for SARNegBinFlow.fit(sampler='gibbs')."""

    def test_gibbs_jax_backend_returns_inference_data(self):
        """backend='jax' (sparsax-sparse chain) returns valid InferenceData."""
        import importlib.util

        if importlib.util.find_spec("sparsax") is None:
            pytest.skip("sparsax not installed")
        from neighbayes.models import SARNegBinFlow

        data = _make_flow_data()
        model = SARNegBinFlow(data["y_vec"], data["X"], data["G"])
        idata = model.fit(
            draws=20,
            tune=20,
            chains=2,
            sampler="gibbs",
            backend="jax",
            random_seed=42,
            progressbar=False,
            idata_kwargs={"log_likelihood": True},
        )
        for v in ("beta", "alpha", "rho_d", "rho_o", "rho_w"):
            assert v in idata.posterior
            assert np.isfinite(idata.posterior[v].to_numpy()).all()
        assert "log_likelihood" in idata.children

    def test_gibbs_shapes(self):
        """Gibbs posterior has correct shapes for unrestricted model."""
        from neighbayes.models import SARNegBinFlow

        data = _make_flow_data()
        model = SARNegBinFlow(data["y_vec"], data["X"], data["G"])
        draws, chains = 30, 2
        idata = model.fit(
            draws=draws,
            tune=20,
            chains=chains,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        k = len(model._feature_names)
        assert idata.posterior["beta"].shape == (chains, draws, k)
        assert idata.posterior["rho_d"].shape == (chains, draws)
        assert idata.posterior["rho_o"].shape == (chains, draws)
        assert idata.posterior["rho_w"].shape == (chains, draws)
        assert idata.posterior["alpha"].shape == (chains, draws)

    def test_gibbs_rho_in_bounds(self):
        """Spatial parameters should be within prior bounds."""
        from neighbayes.models import SARNegBinFlow

        data = _make_flow_data()
        model = SARNegBinFlow(data["y_vec"], data["X"], data["G"])
        idata = model.fit(
            draws=30,
            tune=30,
            chains=2,
            sampler="gibbs",
            random_seed=42,
            progressbar=False,
        )
        for param in ["rho_d", "rho_o", "rho_w"]:
            vals = idata.posterior[param].values
            assert vals.min() >= -1.0 - 1e-6, f"{param} below lower bound"
            assert vals.max() <= 1.0 + 1e-6, f"{param} above upper bound"
