"""Fast unit tests for neighbayes.models.base input validation.

Tests _parse_W error paths, SpatialModel.__init__ formula mode, and
durbin_vars validation without running MCMC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from libpysal.graph import Graph

from neighbayes.models._base._shared import _parse_W

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rook_W(n: int = 4) -> np.ndarray:
    """Row-standardized rook W on a line of n units."""
    W = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            W[i, i - 1] = 1.0
        if i < n - 1:
            W[i, i + 1] = 1.0
    rs = W.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return W / rs


def _W_to_graph(W_dense: np.ndarray) -> Graph:
    n = W_dense.shape[0]
    focal, neighbor, weight = [], [], []
    for i in range(n):
        for j in range(n):
            if W_dense[i, j] != 0:
                focal.append(i)
                neighbor.append(j)
                weight.append(W_dense[i, j])
    return Graph.from_arrays(
        np.array(focal, int), np.array(neighbor, int), np.array(weight, float)
    ).transform("r")


# ---------------------------------------------------------------------------
# _parse_W
# ---------------------------------------------------------------------------


class TestParseW:
    """Tests for _parse_W validation."""

    @pytest.fixture
    def W_graph(self):
        return _W_to_graph(_rook_W(4))

    def test_accepts_graph(self, W_graph):
        W_csr, is_row_std = _parse_W(W_graph, n=4)
        assert sp.issparse(W_csr)
        assert W_csr.shape == (4, 4)

    def test_accepts_sparse_matrix(self):
        W_sp = sp.csr_matrix(_rook_W(4))
        W_csr, is_row_std = _parse_W(W_sp, n=4)
        assert sp.issparse(W_csr)
        assert W_csr.shape == (4, 4)

    def test_rejects_legacy_libpysal_W(self):
        """A mock object with .sparse and .transform should raise TypeError."""

        class FakeLegacyW:
            sparse = sp.csr_matrix(_rook_W(4))
            transform = "r"

        with pytest.raises(TypeError, match="legacy libpysal.weights.W"):
            _parse_W(FakeLegacyW(), n=4)

    def test_rejects_wrong_type(self):
        with pytest.raises(TypeError, match="W must be a libpysal.graph.Graph"):
            _parse_W(np.ones((4, 4)), n=4)

    def test_rejects_non_square(self):
        W_rect = sp.csr_matrix(np.ones((3, 4)))
        with pytest.raises(ValueError, match="W must be a square matrix"):
            _parse_W(W_rect, n=4)

    def test_rejects_wrong_size(self):
        W_sp = sp.csr_matrix(_rook_W(4))
        with pytest.raises(ValueError, match="W has shape"):
            _parse_W(W_sp, n=5)

    def test_warns_non_row_standardized(self):
        W = sp.csr_matrix(np.ones((4, 4)))  # Not row-standardized
        with pytest.warns(UserWarning, match="row-standardized"):
            _parse_W(W, n=4)


class TestIsolates:
    """Isolates — units with no neighbor inside the bandwidth — are valid.

    Row-standardizing leaves an isolate's row summing to 0 rather than 1
    because there is nothing to divide by.  That is correct output, not a
    standardization failure, and must not be warned about or routed onto the
    O(n³) eigenvalue path.
    """

    @staticmethod
    def _W_with_isolates(side=4, isolates=(3,)):
        W = _rook_W(side).astype(float)
        for i in isolates:
            W[i, :] = 0.0
            W[:, i] = 0.0
        rs = W.sum(1)
        conn = rs != 0
        W[conn] = W[conn] / rs[conn][:, None]
        return sp.csr_matrix(W)

    def test_isolates_do_not_warn(self, recwarn):
        W = self._W_with_isolates()
        _parse_W(W, n=W.shape[0])
        assert not [w for w in recwarn if "row-standardized" in str(w.message)]

    def test_isolates_keep_the_row_standardized_flag(self):
        """False here would divert a valid, common W onto the eigenvalue path."""
        W = self._W_with_isolates()
        _, row_std = _parse_W(W, n=W.shape[0])
        assert row_std is True

    def test_all_zero_W_still_warns(self):
        W = sp.csr_matrix((4, 4))
        with pytest.warns(UserWarning, match="row-standardized"):
            _parse_W(W, n=4)

    def test_partially_standardized_W_still_warns(self):
        """A row summing to neither 0 nor 1 is a real failure."""
        W = _rook_W(4).astype(float)
        rs = W.sum(1)
        W = W / rs[:, None]
        W[2, :] *= 3.0  # row 2 now sums to 3
        with pytest.warns(UserWarning, match="row-standardized"):
            _parse_W(sp.csr_matrix(W), n=W.shape[0])

    @pytest.mark.parametrize("rho", [0.2, 0.5, 0.8, 0.95])
    def test_multiplier_closed_forms_match_brute_force(self, rho):
        """The isolate correction must be exact, not approximate.

        An isolate's row of ``(I - ρW)⁻¹`` is ``e_i`` (row sum 1, not
        ``1/(1-ρ)``); for ``(I - ρW)⁻¹W`` it is zero.  Without the correction
        the shortcut overstates total impacts, increasingly so as ρ → 1.
        """
        from neighbayes.models.cross_section.sar import SAR

        W = self._W_with_isolates()
        n = W.shape[0]
        rng = np.random.default_rng(0)
        model = SAR(y=rng.normal(size=n), X=rng.normal(size=(n, 1)), W=W)
        assert model._n_isolates == 1

        Wd = W.toarray()
        M = np.linalg.inv(np.eye(n) - rho * Wd)
        draws = np.array([rho])
        assert np.allclose(model._batch_mean_row_sum(draws), M.sum(1).mean())
        assert np.allclose(model._batch_mean_row_sum_MW(draws), (M @ Wd).sum(1).mean())

    def test_no_isolates_path_is_unchanged(self):
        from neighbayes.models.cross_section.sar import SAR

        W = _rook_W(4).astype(float)
        W = sp.csr_matrix(W / W.sum(1)[:, None])
        n = W.shape[0]
        rng = np.random.default_rng(0)
        model = SAR(y=rng.normal(size=n), X=rng.normal(size=(n, 1)), W=W)
        assert model._n_isolates == 0
        rho = np.array([0.2, 0.6, 0.9])
        assert np.allclose(model._batch_mean_row_sum(rho), 1.0 / (1.0 - rho))
        assert np.allclose(model._batch_mean_row_sum_MW(rho), 1.0 / (1.0 - rho))


# ---------------------------------------------------------------------------
# SpatialModel.__init__ error paths
# ---------------------------------------------------------------------------


class TestSpatialModelInit:
    """Test SpatialModel constructor validation (no MCMC)."""

    @pytest.fixture
    def W_graph(self):
        return _W_to_graph(_rook_W(4))

    def test_formula_mode_requires_data(self, W_graph):
        from neighbayes.models.cross_section.ols import OLS

        with pytest.raises(ValueError, match="data must be provided"):
            OLS(formula="y ~ x1", data=None, W=W_graph)

    def test_matrix_mode_creates_model(self, W_graph):
        from neighbayes.models.cross_section.ols import OLS

        rng = np.random.default_rng(0)
        model = OLS(y=rng.standard_normal(4), X=rng.standard_normal((4, 2)), W=W_graph)
        assert model._y.shape == (4,)

    def test_no_formula_no_matrices_raises(self, W_graph):
        from neighbayes.models.cross_section.ols import OLS

        with pytest.raises(ValueError, match="Provide either"):
            OLS(W=W_graph)

    def test_durbin_vars_unknown_raises(self, W_graph):
        from neighbayes.models.cross_section.slx import SLX

        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="durbin_vars contains names not found"):
            SLX(
                y=rng.standard_normal(4),
                X=rng.standard_normal((4, 2)),
                W=W_graph,
                durbin_vars=["nonexistent"],
            )
