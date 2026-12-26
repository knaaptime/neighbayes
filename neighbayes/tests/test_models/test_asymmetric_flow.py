"""Tests for asymmetric k_d ≠ k_o support in flow design matrices, DGP, and models."""

from __future__ import annotations

import numpy as np
import pytest
from libpysal.graph import Graph

from neighbayes.graph import flow_design_matrix


def _make_ring_graph(n: int) -> Graph:
    """Build a simple ring-contiguity Graph for n units (row-standardized)."""
    focal = np.concatenate([np.arange(n), np.arange(n)])
    neighbor = np.concatenate([np.roll(np.arange(n), 1), np.roll(np.arange(n), -1)])
    weight = np.ones(len(focal), dtype=float)
    G = Graph.from_arrays(focal, neighbor, weight)
    return G.transform("r")


# ---------------------------------------------------------------------------
# FlowDesignMatrix asymmetric tests
# ---------------------------------------------------------------------------


class TestFlowDesignMatrix:
    """flow_design_matrix with separate destination and origin attributes."""

    n = 4

    def attributes(self, k_d=2, k_o=1):
        rng = np.random.default_rng(42)
        return rng.standard_normal((self.n, k_d)), rng.standard_normal((self.n, k_o))

    @pytest.mark.parametrize("k_d, k_o", [(2, 1), (3, 1), (2, 2)])
    def test_blocks(self, k_d, k_o):
        """Flow ``i*n + j`` runs from origin ``i`` to destination ``j``."""
        Xd, Xo = self.attributes(k_d, k_o)
        dm = flow_design_matrix(Xd, Xo)
        origin, destination = np.divmod(np.arange(self.n**2), self.n)
        assert (dm.k_d, dm.k_o) == (k_d, k_o)
        np.testing.assert_array_equal(dm.X_dest, Xd[destination])
        np.testing.assert_array_equal(dm.X_orig, Xo[origin])
        np.testing.assert_array_equal(
            dm.X_intra, Xd[destination] * (origin == destination)[:, None]
        )
        np.testing.assert_array_equal(
            dm.combined,
            np.column_stack(
                [
                    np.ones(self.n**2),
                    dm.intra_indicator,
                    dm.X_dest,
                    dm.X_orig,
                    dm.X_intra,
                ]
            ),
        )

    def test_distance_is_last(self):
        dist = np.abs(np.random.default_rng(0).standard_normal((self.n, self.n)))
        dm = flow_design_matrix(*self.attributes(), dist=dist)
        assert dm.combined.shape[1] == 1 + 1 + 2 + 1 + 2 + 1
        np.testing.assert_array_equal(dm.combined[:, -1], np.log1p(dist).ravel())

    def test_feature_names(self):
        names = flow_design_matrix(*self.attributes()).feature_names
        assert names == [
            "intercept", "intra_indicator", "dest_x0", "dest_x1", "orig_y0",
            "intra_x0", "intra_x1",
        ]  # fmt: skip
        named = flow_design_matrix(
            *self.attributes(), col_names=["a", "b"], col_names_o=["c"]
        ).feature_names
        assert named[2:5] == ["dest_a", "dest_b", "orig_c"]
        same = flow_design_matrix(*self.attributes(2, 2), col_names=["a", "b"])
        assert same.feature_names[4:6] == ["orig_a", "orig_b"]

    def test_row_counts_must_agree(self):
        with pytest.raises(ValueError, match="same number of rows"):
            flow_design_matrix(np.eye(4), np.eye(3))


# ---------------------------------------------------------------------------
# DGP asymmetric tests
# ---------------------------------------------------------------------------


class TestDGPAsymmetric:
    """Tests for DGP functions with k_d ≠ k_o."""

    def test_generate_flow_data_asymmetric(self):
        """simulate_sar_flow works with beta_d and beta_o of different lengths."""
        from neighbayes.dgp import simulate_sar_flow

        n = 5
        data = simulate_sar_flow(
            n=n,
            rho_d=0.15,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=[1.0, -0.5],
            beta_o=[0.5],
            sigma=1.0,
            seed=42,
        )
        assert data["design"].k_d == 2
        assert data["design"].k_o == 1
        assert data["beta_d"].shape == (2,)
        assert data["beta_o"].shape == (1,)
        assert data["X_regional_d"].shape == (n, 2)
        assert data["X_regional_o"].shape == (n, 1)
        # Combined design: intercept(1) + ia(1) + dest(2) + orig(1) + intra(2) + dist(1)
        assert data["X"].shape[1] == 8

    def test_generate_flow_data_asymmetric_beta_layout(self):
        """Beta layout in asymmetric DGP places coefficients correctly."""
        from neighbayes.dgp import simulate_sar_flow

        n = 5
        beta_d = [1.0, -0.5]
        beta_o = [0.5]
        data = simulate_sar_flow(
            n=n,
            rho_d=0.15,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=beta_d,
            beta_o=beta_o,
            sigma=1.0,
            seed=42,
        )
        # Feature names should reflect k_d=2, k_o=1
        names = data["col_names"]
        assert "dest_x0" in names
        assert "dest_x1" in names
        assert "orig_y0" in names

    def test_generate_negbin_flow_data_asymmetric(self):
        """simulate_sar_negbin_flow works with k_d ≠ k_o."""
        from neighbayes.dgp import simulate_sar_negbin_flow

        data = simulate_sar_negbin_flow(
            n=5,
            k_d=2,
            k_o=1,
            beta_d=[1.0, -0.5],
            beta_o=[0.5],
            seed=42,
        )
        assert data["Xd"].shape[1] == 2
        assert data["Xo"].shape[1] == 1
        assert data["design"].k_d == 2
        assert data["design"].k_o == 1

    def test_generate_panel_flow_data_asymmetric(self):
        """simulate_sar_flow panels work with k_d ≠ k_o."""
        from neighbayes.dgp import simulate_sar_flow

        data = simulate_sar_flow(
            n=5,
            T=3,
            beta_d=[1.0, -0.5],
            beta_o=[0.5],
            sigma=1.0,
            seed=42,
            pair_effects="fixed",
        )
        assert data["beta_d"].shape == (2,)
        assert data["beta_o"].shape == (1,)


# ---------------------------------------------------------------------------
# Model class asymmetric tests
# ---------------------------------------------------------------------------


class TestModelAsymmetric:
    """Tests for flow model classes with k_d ≠ k_o."""

    def test_model_infers_kd_ko_from_colnames(self):
        """FlowModel infers k_d and k_o from dest_*/orig_* column names."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models import SARFlow

        data = simulate_sar_flow(
            n=5,
            rho_d=0.15,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=[1.0, -0.5],
            beta_o=[0.5],
            sigma=1.0,
            seed=42,
        )
        model = SARFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        assert model._k_d == 2
        assert model._k_o == 1

    def test_effects_asymmetric_shape(self):
        """Impacts have correct shapes when k_d ≠ k_o."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models import OLSFlow

        data = simulate_sar_flow(
            n=5,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=[1.0, -0.5],
            beta_o=[0.5],
            sigma=0.1,
            seed=42,
        )
        model = OLSFlow(
            np.log(data["y_vec"]),
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        model.fit(draws=30, tune=30, chains=1, progressbar=False, random_seed=0)

        posterior = model._compute_impacts_posterior()
        # dest effects: k_d=2, orig effects: k_o=1, combined: k_d+k_o=3
        assert posterior["dest_total"].shape[1] == 2
        assert posterior["orig_total"].shape[1] == 1
        assert posterior["total"].shape[1] == 3  # concatenated when k_d != k_o

    def test_effects_symmetric_shape(self):
        """Impacts have correct shapes when k_d == k_o (symmetric)."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models import OLSFlow

        data = simulate_sar_flow(
            n=5,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=0.1,
            seed=42,
        )
        model = OLSFlow(
            np.log(data["y_vec"]),
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        model.fit(draws=30, tune=30, chains=1, progressbar=False, random_seed=0)

        posterior = model._compute_impacts_posterior()
        # dest effects: k_d=1, orig effects: k_o=1, combined: k_d=1 (summed)
        assert posterior["dest_total"].shape[1] == 1
        assert posterior["orig_total"].shape[1] == 1
        assert posterior["total"].shape[1] == 1  # summed when k_d == k_o
