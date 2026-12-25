"""Tests for AAA rational approximation log-determinant."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from sksparse.klu import KLUFactor
from sksparse.umfpack import UMFFactor

from neighbayes._logdet import make_logdet_numpy_fn, make_logdet_numpy_vec_fn
from neighbayes._logdet._aaa import (
    AAAPrecompute,
    _aaa_algorithm,
    _aaa_algorithm_lazy,
    _adaptive_n_coarse,
    aaa_logdet_eval,
    aaa_logdet_eval_vec,
    aaa_logdet_precompute,
)
from neighbayes._sparse_lu import CachedSparseSolver, LULogdet

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_symmetric_W():
    """Small symmetric rook contiguity W (for ground-truth comparison)."""
    from libpysal import graph

    from neighbayes import dgp

    gdf = dgp.simulate_sar(n_side=20, create_gdf=True)
    W = graph.Graph.build_contiguity(gdf, rook=True).transform("r").sparse.toarray()
    return sp.csr_matrix(W.astype(np.float64))


@pytest.fixture
def small_nonsymmetric_W():
    """Small non-symmetric W (KNN-like directed graph)."""
    np.random.seed(42)
    n = 20
    # Build a directed KNN graph: each node connects to 3 random neighbors
    rows, cols, vals = [], [], []
    for i in range(n):
        # Pick 3 random neighbors (not self)
        neighbors = np.random.choice(
            [j for j in range(n) if j != i], size=3, replace=False
        )
        for j in neighbors:
            rows.append(i)
            cols.append(j)
            vals.append(1.0)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    # Row-standardize
    degrees = np.array(A.getnnz(axis=1), dtype=np.float64)
    D_inv = sp.diags(1.0 / degrees)
    W = D_inv @ A
    return sp.csr_matrix(W.astype(np.float64))


@pytest.fixture
def small_eigs(small_symmetric_W):
    return np.linalg.eigvals(small_symmetric_W.toarray())


# ---------------------------------------------------------------------------
# LU logdet
# ---------------------------------------------------------------------------


class TestLULogdet:
    @pytest.mark.parametrize("backend", ["klu", "umfpack", "auto"])
    @pytest.mark.parametrize("rhos", [(0.1, 0.7, 0.2), (0.0, 0.3), (0.5, 0.0, 0.9)])
    def test_matches_dense(self, monkeypatch, backend, rhos):
        """Exact at every ρ, in any order, from one symbolic analysis.

        At ρ = 0 sparse arithmetic would drop ``W``'s entries, and KLU refactorized
        on a pattern its analysis did not cover returns wrong values silently.
        """
        monkeypatch.setenv("NEIGHBAYES_SPARSE_BACKEND", backend)
        W = _knn_W(300, k=6)
        logdet = LULogdet(W)
        for rho in rhos:
            exact = np.linalg.slogdet(np.eye(300) - rho * W.toarray())[1]
            assert abs(logdet(rho) - exact) < 1e-9

    @pytest.mark.parametrize("backend", ["klu", "umfpack"])
    def test_singular_is_minus_infinity(self, monkeypatch, backend):
        monkeypatch.setenv("NEIGHBAYES_SPARSE_BACKEND", backend)
        logdet = LULogdet(sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]]))
        assert logdet(1.0) == -np.inf
        np.testing.assert_allclose(logdet(0.5), np.log(0.75))

    def test_dense_patterns_go_to_umfpack(self):
        """A dense flow pattern goes to UMFPACK and a sparse graph to KLU."""
        W = _knn_W(36, k=6)
        eye = sp.identity(36)
        flow = sp.kron(W, eye) + sp.kron(eye, W) + sp.kron(W, W)
        for M, factor in ((flow, UMFFactor), (_knn_W(300, k=4), KLUFactor)):
            logdet = LULogdet(M)
            logdet(0.2)
            assert isinstance(logdet._lu._factor, factor)

    def test_spline_grid_starting_at_zero(self):
        """``lu_spline`` puts its first node on ``rho_min``; 0 must not break it."""
        W = _knn_W(300, k=6)
        fn = make_logdet_numpy_fn(W, None, "lu_spline", 0.0, 0.95)
        eigs = np.linalg.eigvals(W.toarray())
        for rho in (0.2, 0.5, 0.9):
            exact = np.sum(np.log(np.abs(1.0 - rho * eigs)))
            assert abs(fn(rho) - exact) < 1e-3

    def test_context_survives_a_check_at_zero(self):
        """``logdet_at(0.0)`` before a fit must not poison the context's grid."""
        from neighbayes._logdet._aaa import AAAContext

        W = _knn_W(300, k=6)
        checked = AAAContext(W)
        assert abs(checked.logdet_at(0.0)) < 1e-12
        pre = checked.fit_on(-0.9, 0.95)
        fresh = AAAContext(W).fit_on(-0.9, 0.95)
        for rho in (-0.5, 0.5, 0.9):
            assert abs(aaa_logdet_eval(pre, rho) - aaa_logdet_eval(fresh, rho)) < 1e-9


# ---------------------------------------------------------------------------
# AAA algorithm
# ---------------------------------------------------------------------------


class TestAAAAlgorithm:
    def test_polynomial_function(self):
        """AAA should exactly reproduce a polynomial with enough points."""
        z = np.linspace(-1, 1, 100)
        f = z**2  # simple polynomial
        sp_z, sp_f, w = _aaa_algorithm(z, f, tol=1e-12)
        # Should need very few support points for a polynomial
        assert len(sp_z) <= 10
        # Evaluate at a test point
        rho = 0.5
        diff = rho - sp_z
        n_val = np.sum(w * sp_f / diff)
        d_val = np.sum(w / diff)
        result = n_val / d_val
        assert abs(result - 0.25) < 1e-10

    def test_rational_function(self):
        """AAA should exactly reproduce a rational function."""
        z = np.linspace(0.1, 0.9, 100)
        f = 1.0 / (1.0 - z)  # has a pole at z=1
        sp_z, sp_f, w = _aaa_algorithm(z, f, tol=1e-12)
        # Should converge fast for a simple rational
        assert len(sp_z) <= 10
        # Evaluate
        rho = 0.5
        diff = rho - sp_z
        n_val = np.sum(w * sp_f / diff)
        d_val = np.sum(w / diff)
        result = n_val / d_val
        assert abs(result - 2.0) < 1e-10

    def test_log_function(self):
        """AAA should approximate log(1 - rho*x) well."""
        z = np.linspace(0.1, 0.8, 200)
        x = 0.7  # fixed eigenvalue
        f = np.log(np.abs(1.0 - z * x))
        sp_z, sp_f, w = _aaa_algorithm(z, f, tol=1e-10)
        # Should converge in a few points
        assert len(sp_z) <= 20
        # Check accuracy at several points
        for rho in [0.15, 0.3, 0.45, 0.6, 0.75]:
            diff = rho - sp_z
            n_val = np.sum(w * sp_f / diff)
            d_val = np.sum(w / diff)
            result = n_val / d_val
            exact = np.log(np.abs(1.0 - rho * x))
            assert abs(result - exact) < 1e-8, f"rho={rho}: {result} vs {exact}"


# ---------------------------------------------------------------------------
# Precompute
# ---------------------------------------------------------------------------


class TestPrecompute:
    def test_returns_precompute(self, small_symmetric_W):
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.1, rho_max=0.8)
        assert isinstance(pre, AAAPrecompute)
        assert pre.n == small_symmetric_W.shape[0]
        assert len(pre.support_points) >= 2
        assert len(pre.support_points) == len(pre.support_values)
        assert len(pre.support_points) == len(pre.weights)

    def test_nonsymmetric_W(self, small_nonsymmetric_W):
        """Should work with non-symmetric W."""
        pre = aaa_logdet_precompute(small_nonsymmetric_W, rho_min=0.1, rho_max=0.8)
        assert isinstance(pre, AAAPrecompute)
        assert pre.n == small_nonsymmetric_W.shape[0]

    def test_custom_interval(self, small_symmetric_W):
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.2, rho_max=0.7)
        assert pre.rho_min == 0.2
        assert pre.rho_max == 0.7


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


class TestAccuracy:
    def test_accuracy_symmetric(self, small_symmetric_W, small_eigs):
        """AAA should match exact logdet for symmetric W."""
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.1, rho_max=0.8)
        for rho in [0.15, 0.3, 0.45, 0.6, 0.75]:
            exact = np.sum(np.log(np.abs(1.0 - rho * small_eigs)))
            approx = aaa_logdet_eval(pre, rho)
            assert abs(approx - exact) < 1e-6, f"rho={rho}: {approx} vs {exact}"

    def test_accuracy_nonsymmetric(self, small_nonsymmetric_W):
        """AAA should match exact logdet for non-symmetric W."""
        pre = aaa_logdet_precompute(small_nonsymmetric_W, rho_min=0.1, rho_max=0.8)
        n = small_nonsymmetric_W.shape[0]
        for rho in [0.15, 0.3, 0.45, 0.6, 0.75]:
            A = sp.eye(n, format="csc") - rho * small_nonsymmetric_W
            exact = np.linalg.slogdet(A.toarray())[1]
            approx = aaa_logdet_eval(pre, rho)
            assert abs(approx - exact) < 1e-6, f"rho={rho}: {approx} vs {exact}"

    def test_exact_at_support_points(self, small_symmetric_W, small_eigs):
        """At support points, the approximant should be exact."""
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.1, rho_max=0.8)
        for sp_rho, sp_val in zip(pre.support_points, pre.support_values):
            val = aaa_logdet_eval(pre, float(sp_rho))
            assert abs(val - sp_val) < 1e-10


# ---------------------------------------------------------------------------
# Vectorized evaluation
# ---------------------------------------------------------------------------


class TestVectorized:
    def test_vec_matches_scalar(self, small_symmetric_W):
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.1, rho_max=0.8)
        rhos = np.linspace(0.15, 0.75, 50)
        vec_vals = aaa_logdet_eval_vec(pre, rhos)
        scalar_vals = np.array([aaa_logdet_eval(pre, r) for r in rhos])
        assert np.allclose(vec_vals, scalar_vals, atol=1e-10)

    def test_vec_shape(self, small_symmetric_W):
        pre = aaa_logdet_precompute(small_symmetric_W, rho_min=0.1, rho_max=0.8)
        rhos = np.linspace(0.1, 0.8, 30)
        vals = aaa_logdet_eval_vec(pre, rhos)
        assert vals.shape == (30,)


# ---------------------------------------------------------------------------
# Factory integration
# ---------------------------------------------------------------------------


class TestFactory:
    def test_scalar_factory(self, small_symmetric_W, small_eigs):
        fn = make_logdet_numpy_fn(
            small_symmetric_W, small_eigs, method="lu_aaa", rho_min=0.1, rho_max=0.8
        )
        for rho in [0.2, 0.3, 0.5, 0.7]:
            exact = np.sum(np.log(np.abs(1.0 - rho * small_eigs)))
            approx = fn(rho)
            assert abs(approx - exact) < 1e-6, f"rho={rho}: {approx} vs {exact}"

    def test_vec_factory(self, small_symmetric_W, small_eigs):
        fn = make_logdet_numpy_vec_fn(
            small_symmetric_W, small_eigs, method="lu_aaa", rho_min=0.1, rho_max=0.8
        )
        rhos = np.linspace(0.15, 0.75, 40)
        vals = fn(rhos)
        exact = np.array([np.sum(np.log(np.abs(1.0 - r * small_eigs))) for r in rhos])
        assert np.allclose(vals, exact, atol=1e-6)

    def test_factory_nonsymmetric(self, small_nonsymmetric_W):
        """Factory should work with non-symmetric W via AAA."""
        eigs = np.linalg.eigvals(small_nonsymmetric_W.toarray())
        fn = make_logdet_numpy_fn(
            small_nonsymmetric_W, eigs, method="lu_aaa", rho_min=0.1, rho_max=0.8
        )
        for rho in [0.2, 0.5]:
            exact = np.sum(np.log(np.abs(1.0 - rho * eigs)))
            approx = fn(rho)
            assert abs(approx - exact) < 1e-6, f"rho={rho}: {approx} vs {exact}"

    def test_factory_T(self, small_symmetric_W, small_eigs):
        fn = make_logdet_numpy_fn(
            small_symmetric_W,
            small_eigs,
            method="lu_aaa",
            rho_min=0.1,
            rho_max=0.8,
            T=3,
        )
        rho = 0.5
        exact = 3.0 * np.sum(np.log(np.abs(1.0 - rho * small_eigs)))
        assert abs(fn(rho) - exact) < 1e-6


# ---------------------------------------------------------------------------
# Coarse-grid size = LU factorization count
# ---------------------------------------------------------------------------


def _knn_W(n: int, k: int = 6, seed: int = 0) -> sp.csr_matrix:
    """Row-standardized directed KNN graph (non-symmetric → AAA path)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(size=(n, 2))
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    A = sp.csr_matrix((np.ones(n * k), (rows, idx.ravel())), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(1.0 / deg) @ A).tocsr()


class TestAdaptiveNCoarse:
    """The coarse-grid size (= number of exact LU factorizations) is adaptive.

    The old docstring advertised "~6-15 LU factorizations" — that was the AAA
    *support* count; the code actually factorized at every one of the 30
    coarse-grid nodes.  These tests pin the corrected, adaptive behavior.
    """

    def test_interval_within_0_9_draws_14(self):
        # Within |ρ| ≤ 0.9 an estimate lies at least 0.1 from the nearest
        # singularity; 14 nodes (7 support points) kept the ML bias in ρ under
        # 1e-4 there on every weights matrix in the calibration sweeps.
        assert _adaptive_n_coarse(0.1, 0.8) == 14
        assert _adaptive_n_coarse(-0.9, 0.9) == 14

    def test_interval_past_0_9_draws_18(self):
        # 18 nodes (9 support points) covered true ρ out to |ρ| = 0.98.
        assert _adaptive_n_coarse(-0.5, 0.95) == 18
        assert _adaptive_n_coarse(-0.95, 0.5) == 18
        assert _adaptive_n_coarse(0.85, 0.99) == 18
        assert _adaptive_n_coarse(-0.99, 0.99) == 18

    def test_node_cap_env_var(self, monkeypatch):
        monkeypatch.setenv("NEIGHBAYES_LOGDET_NODE_CAP", "12")
        assert _adaptive_n_coarse(-0.99, 0.99) == 12

    def test_n_coarse_equals_lu_factorization_count(self):
        """`_aaa_algorithm_lazy` evaluates exactly n_coarse times (one LU each)."""
        calls = {"n": 0}

        def counting_eval(rho):
            calls["n"] += 1
            return np.log(abs(1.0 - 0.5 * rho))  # cheap stand-in for one LU

        z = np.linspace(0.1, 0.8, 200)
        for n_coarse in (12, 16, 30):
            calls["n"] = 0
            _aaa_algorithm_lazy(z, counting_eval, tol=1e-12, n_coarse=n_coarse)
            assert calls["n"] == n_coarse

    @pytest.mark.parametrize("n_coarse, expected", [(12, 12), (None, 14)])
    def test_precompute_factorizes_n_coarse_times(
        self, monkeypatch, n_coarse, expected
    ):
        """``n_coarse`` factorizations, 14 by default on this interval."""
        calls = []
        real = CachedSparseSolver.factorize
        monkeypatch.setattr(
            CachedSparseSolver,
            "factorize",
            lambda self, theta: calls.append(theta) or real(self, theta),
        )
        aaa_logdet_precompute(
            _knn_W(200, k=6), rho_min=0.1, rho_max=0.8, n_coarse=n_coarse
        )
        assert len(calls) == expected


class TestWideIntervalAccuracy:
    """AAA holds accuracy on wide/near-singular intervals with the full grid."""

    def test_wide_interval_symmetric(self):
        W = _knn_W(400, k=6)  # directed → genuine AAA path
        n = W.shape[0]
        eye = sp.eye(n, format="csc")
        Wc = sp.csc_matrix(W)
        # A fixed budget of 20 factorizations, so the test measures the algorithm's
        # pointwise accuracy on a wide interval.  The default count targets the
        # bias an estimate of ρ carries, not pointwise error (see
        # ``_adaptive_n_coarse``), and returns 18 here.
        pre = aaa_logdet_precompute(W, rho_min=-0.95, rho_max=0.95, n_coarse=20)
        for rho in (-0.9, -0.5, 0.0, 0.5, 0.9):
            exact = np.linalg.slogdet((eye - rho * Wc).toarray())[1]
            approx = aaa_logdet_eval(pre, rho)
            assert abs(approx - exact) < 1e-5, f"rho={rho}: {approx} vs {exact}"


def _rook_W(side: int):
    """Row-standardized rook contiguity on a side × side lattice."""
    import scipy.sparse as sp

    path = sp.diags([np.ones(side - 1), np.ones(side - 1)], [-1, 1])
    eye = sp.eye(side)
    A = (sp.kron(path, eye) + sp.kron(eye, path)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(1.0 / deg) @ A).tocsr()


class TestSpuriousPoles:
    """Poles inside the unit disk approximate no singularity and are removed."""

    def test_fit_has_no_pole_inside_unit_disk(self):
        # On a 50 × 50 rook lattice the raw AAA fit at 16 nodes on the full
        # stability region places a pole at ρ ≈ -0.29, where the Jacobian is
        # analytic; the fitted approximant must not keep it.
        from neighbayes._logdet._aaa import aaa_poles, chol_aaa_logdet_precompute

        pre = chol_aaa_logdet_precompute(
            _rook_W(50), rho_min=-0.99, rho_max=0.99, n_coarse=16
        )
        assert np.all(np.abs(aaa_poles(pre.support_points, pre.weights)) >= 1.0)

    def test_cleanup_removes_the_raw_fits_pole(self):
        from neighbayes._logdet._aaa import (
            CholAAAContext,
            _aaa_algorithm,
            _remove_spurious_poles,
            aaa_poles,
        )

        ctx = CholAAAContext(_rook_W(50))
        lo, hi, m = -0.99, 0.99, 16
        k = np.arange(1, m + 1)
        z = 0.5 * (hi - lo) * np.cos((2 * k - 1) * np.pi / (2 * m)) + 0.5 * (hi + lo)
        f = np.array([ctx.logdet_at(r) for r in z])
        sp_z, sp_f, w = _aaa_algorithm(z, f, tol=1e-13, max_iter=30)
        assert np.any(np.abs(aaa_poles(sp_z, w)) < 1.0)
        sp_z, sp_f, w = _remove_spurious_poles(z, f, sp_z, sp_f, w)
        assert np.all(np.abs(aaa_poles(sp_z, w)) >= 1.0)
        # The cleaned fit still interpolates the function to the accuracy of a
        # clean fit with one support point fewer.
        grid = np.linspace(-0.9, 0.9, 41)
        exact = np.array([ctx.logdet_at(r) for r in grid])
        diff = grid[:, None] - sp_z[None, :]
        approx = (w / diff) @ sp_f / (w / diff).sum(axis=1)
        assert np.max(np.abs(approx - exact)) < 0.05

    def test_reach_shrinks_as_nodes_are_added(self):
        from neighbayes._logdet._aaa import aaa_reach, chol_aaa_logdet_precompute

        W = _rook_W(50)
        reach = [
            aaa_reach(
                chol_aaa_logdet_precompute(W, rho_min=-0.99, rho_max=0.99, n_coarse=m)
            )[0]
            for m in (14, 18, 22)
        ]
        assert 0.0 < reach[2] < reach[1] < reach[0] < 0.1
