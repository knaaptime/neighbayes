"""Tests for neighbayes._ops — Kronecker-factored flow solve ops.

Covers:
- Numerical equivalence of KroneckerFlowSolveOp vs reference Kronecker solve.
- Numerical equivalence of KroneckerFlowSolveMatrixOp vs reference.
- VJP correctness via pytensor.gradient.verify_grad.
- logp compile smoke test at a moderate n to catch regressions.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.sparse as sp
from pytensor.gradient import verify_grad

from neighbayes.models import SARNegBinFlow
from neighbayes.tests.helpers import flow_form

sar_negbin_separable = flow_form(SARNegBinFlow, separable=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ring_W(n: int) -> sp.csr_matrix:
    """Row-standardized ring-contiguity weight matrix (n × n)."""
    row = np.concatenate([np.arange(n), np.arange(n)])
    col = np.concatenate([(np.arange(n) - 1) % n, (np.arange(n) + 1) % n])
    data = np.ones(2 * n, dtype=np.float64)
    W = sp.csr_matrix((data, (row, col)), shape=(n, n))
    # row-standardize
    d = np.array(W.sum(axis=1)).ravel()
    W = sp.diags(1.0 / d) @ W
    return W.tocsr()


def _kron_ref(rd, ro, W, b):
    """Reference Kronecker solve: eta = (Lo ⊗ Ld)^{-1} b via dense Kronecker.

    A = I - rho_d (I⊗W) - rho_o (W⊗I) + rho_d*rho_o (W⊗W)
      = (I - rho_o W) ⊗ (I - rho_d W) = Lo ⊗ Ld
    """
    n = W.shape[0]
    I = np.eye(n)
    Ld = I - rd * W.toarray()
    Lo = I - ro * W.toarray()
    A = np.kron(Lo, Ld)
    return np.linalg.solve(A, b)


def _kron_ref_matrix(rd, ro, W, B):
    """Reference Kronecker matrix solve column by column."""
    return np.column_stack([_kron_ref(rd, ro, W, B[:, t]) for t in range(B.shape[1])])


def _flow_weight_mats(
    W: sp.csr_matrix,
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Build unrestricted flow weight matrices from an n x n spatial weight matrix."""
    n = W.shape[0]
    I = sp.eye(n, format="csr")
    Wd = sp.kron(I, W, format="csr")
    Wo = sp.kron(W, I, format="csr")
    Ww = sp.kron(W, W, format="csr")
    return Wd, Wo, Ww


def _unrestricted_ref(rd, ro, rw, W, b):
    """Reference unrestricted flow solve using a dense n^2 x n^2 system."""
    Wd, Wo, Ww = _flow_weight_mats(W)
    N = W.shape[0] ** 2
    A = (sp.eye(N, format="csr") - rd * Wd - ro * Wo - rw * Ww).toarray()
    return np.linalg.solve(A, b)


def _unrestricted_ref_matrix(rd, ro, rw, W, B):
    """Reference unrestricted matrix solve column by column."""
    return np.column_stack(
        [_unrestricted_ref(rd, ro, rw, W, B[:, t]) for t in range(B.shape[1])]
    )


# ---------------------------------------------------------------------------
# SparseFlowSolveOp — numerical correctness
# ---------------------------------------------------------------------------


class TestSparseFlowSolveOp:
    @pytest.mark.parametrize("n", [3, 4])
    def test_matches_reference_unrestricted_solve(self, n):
        from neighbayes._ops import SparseFlowSolveOp

        rng = np.random.default_rng(10)
        W = _ring_W(n)
        Wd, Wo, Ww = _flow_weight_mats(W)
        rd, ro, rw = 0.2, -0.1, 0.05
        b = rng.normal(size=n * n)

        solve_op = SparseFlowSolveOp(Wd, Wo, Ww)
        rd_t = pt.dscalar("rd")
        ro_t = pt.dscalar("ro")
        rw_t = pt.dscalar("rw")
        b_t = pt.dvector("b")
        eta_t = solve_op(rd_t, ro_t, rw_t, b_t)
        f = pytensor.function([rd_t, ro_t, rw_t, b_t], eta_t)

        got = f(rd, ro, rw, b)
        ref = _unrestricted_ref(rd, ro, rw, W, b)
        np.testing.assert_allclose(got, ref, atol=1e-10)


class TestSparseFlowSolveOpVJP:
    def test_vjp_rho_and_rhs(self):
        from neighbayes._ops import SparseFlowSolveOp

        n = 3
        W = _ring_W(n)
        Wd, Wo, Ww = _flow_weight_mats(W)
        rng = np.random.default_rng(11)
        b_val = rng.normal(size=n * n)
        rd_val = np.asarray(0.2)
        ro_val = np.asarray(-0.1)
        rw_val = np.asarray(0.05)

        solve_op = SparseFlowSolveOp(Wd, Wo, Ww)

        def f_scalar(rd, ro, rw, b):
            return pt.sum(solve_op(rd, ro, rw, b))

        verify_grad(
            f_scalar,
            [rd_val, ro_val, rw_val, b_val],
            rng=rng,
            eps=1e-5,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )


# ---------------------------------------------------------------------------
# SparseFlowSolveMatrixOp — numerical correctness
# ---------------------------------------------------------------------------


class TestSparseFlowSolveMatrixOp:
    @pytest.mark.parametrize("T", [1, 3])
    def test_matches_reference_unrestricted_matrix_solve(self, T):
        from neighbayes._ops import SparseFlowSolveMatrixOp

        n = 3
        rng = np.random.default_rng(12)
        W = _ring_W(n)
        Wd, Wo, Ww = _flow_weight_mats(W)
        rd, ro, rw = 0.15, 0.1, -0.05
        B = rng.normal(size=(n * n, T))

        solve_op = SparseFlowSolveMatrixOp(Wd, Wo, Ww)
        rd_t = pt.dscalar()
        ro_t = pt.dscalar()
        rw_t = pt.dscalar()
        B_t = pt.dmatrix()
        H_t = solve_op(rd_t, ro_t, rw_t, B_t)
        f = pytensor.function([rd_t, ro_t, rw_t, B_t], H_t)

        got = f(rd, ro, rw, B)
        ref = _unrestricted_ref_matrix(rd, ro, rw, W, B)
        np.testing.assert_allclose(got, ref, atol=1e-10)


class TestSparseFlowSolveMatrixOpVJP:
    def test_vjp_rho_and_rhs(self):
        from neighbayes._ops import SparseFlowSolveMatrixOp

        n, T = 3, 2
        W = _ring_W(n)
        Wd, Wo, Ww = _flow_weight_mats(W)
        rng = np.random.default_rng(13)
        B_val = rng.normal(size=(n * n, T))
        rd_val = np.asarray(0.15)
        ro_val = np.asarray(0.1)
        rw_val = np.asarray(-0.05)

        solve_op = SparseFlowSolveMatrixOp(Wd, Wo, Ww)

        def f_scalar(rd, ro, rw, B):
            return pt.sum(solve_op(rd, ro, rw, B))

        verify_grad(
            f_scalar,
            [rd_val, ro_val, rw_val, B_val],
            rng=rng,
            eps=1e-5,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )


# ---------------------------------------------------------------------------
# KroneckerFlowSolveOp — numerical correctness
# ---------------------------------------------------------------------------


class TestKroneckerFlowSolveOp:
    @pytest.mark.parametrize("n", [4, 6])
    def test_matches_reference_kron_solve(self, n):
        from neighbayes._ops import KroneckerFlowSolveOp

        rng = np.random.default_rng(0)
        W = _ring_W(n)
        rd, ro = 0.3, -0.2
        b = rng.normal(size=n * n)

        solve_op = KroneckerFlowSolveOp(W, n)
        rd_t = pt.dscalar("rd")
        ro_t = pt.dscalar("ro")
        b_t = pt.dvector("b")
        eta_t = solve_op(rd_t, ro_t, b_t)
        f = pytensor.function([rd_t, ro_t, b_t], eta_t)

        got = f(rd, ro, b)
        ref = _kron_ref(rd, ro, W, b)
        np.testing.assert_allclose(got, ref, atol=1e-10)


# ---------------------------------------------------------------------------
# KroneckerFlowSolveOp — VJP (verify_grad)
# ---------------------------------------------------------------------------


class TestKroneckerFlowSolveOpVJP:
    @pytest.mark.parametrize("dense_max", ["0", "512"])
    def test_vjp_on_directed_weights(self, monkeypatch, dense_max):
        """The gradient, by dense LAPACK or sparse LU, against the explicit system."""
        from neighbayes._ops import KroneckerFlowSolveMatrixOp, KroneckerFlowSolveOp

        monkeypatch.setenv("NEIGHBAYES_KRON_DENSE_MAX", dense_max)
        n, rd, ro = 5, 0.3, -0.4
        rng = np.random.default_rng(7)
        W = rng.random((n, n)) * (rng.random((n, n)) < 0.6) / n
        Ld, Lo = np.eye(n) - rd * W, np.eye(n) - ro * W
        A = np.kron(Lo, Ld)
        for cls, shape in (
            (KroneckerFlowSolveOp, (n * n,)),
            (KroneckerFlowSolveMatrixOp, (n * n, 3)),
        ):
            op = cls(sp.csr_matrix(W), n)
            b, g = rng.normal(size=shape), rng.normal(size=shape)
            eta, grads = [[None]], [[None], [None], [None]]
            op.perform(None, [rd, ro, b], eta)
            op._vjp_op.perform(None, [rd, ro, eta[0][0], g], grads)
            eta, v = eta[0][0], np.linalg.solve(A.T, g)
            np.testing.assert_allclose(eta, np.linalg.solve(A, b))
            np.testing.assert_allclose(grads[2][0], v)
            for got, dA in (
                (grads[0], np.kron(Lo, W)),
                (grads[1], np.kron(W, Ld)),
            ):
                np.testing.assert_allclose(got[0], np.sum(v * (dA @ eta)))

    def test_vjp_rho_d_rho_o(self):
        """verify_grad checks all inputs via finite differences."""
        from neighbayes._ops import KroneckerFlowSolveOp

        n = 3
        W = _ring_W(n)
        rng = np.random.default_rng(2)
        b_val = rng.normal(size=n * n)
        rd_val = np.asarray(0.25)
        ro_val = np.asarray(-0.15)

        solve_op = KroneckerFlowSolveOp(W, n)

        def f_scalar(rd, ro, b):
            # Sum to get a scalar for verify_grad
            return pt.sum(solve_op(rd, ro, b))

        verify_grad(
            f_scalar,
            [rd_val, ro_val, b_val],
            rng=rng,
            eps=1e-5,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )


# ---------------------------------------------------------------------------
# KroneckerFlowSolveMatrixOp — numerical correctness
# ---------------------------------------------------------------------------


class TestKroneckerFlowSolveMatrixOp:
    @pytest.mark.parametrize("T", [1, 3])
    def test_matches_reference(self, T):
        from neighbayes._ops import KroneckerFlowSolveMatrixOp

        n = 4
        rng = np.random.default_rng(3)
        W = _ring_W(n)
        rd, ro = 0.2, 0.1
        B = rng.normal(size=(n * n, T))

        solve_op = KroneckerFlowSolveMatrixOp(W, n)
        rd_t = pt.dscalar()
        ro_t = pt.dscalar()
        B_t = pt.dmatrix()
        H_t = solve_op(rd_t, ro_t, B_t)
        f = pytensor.function([rd_t, ro_t, B_t], H_t)

        got = f(rd, ro, B)
        ref = _kron_ref_matrix(rd, ro, W, B)
        np.testing.assert_allclose(got, ref, atol=1e-10)

    def test_output_shape(self):
        from neighbayes._ops import KroneckerFlowSolveMatrixOp

        n, T = 4, 5
        W = _ring_W(n)
        rng = np.random.default_rng(4)
        B = rng.normal(size=(n * n, T))

        solve_op = KroneckerFlowSolveMatrixOp(W, n)
        rd_t = pt.dscalar()
        ro_t = pt.dscalar()
        B_t = pt.dmatrix()
        H_t = solve_op(rd_t, ro_t, B_t)
        f = pytensor.function([rd_t, ro_t, B_t], H_t)
        assert f(0.1, -0.1, B).shape == (n * n, T)


# ---------------------------------------------------------------------------
# KroneckerFlowSolveMatrixOp — VJP (verify_grad)
# ---------------------------------------------------------------------------


class TestKroneckerFlowSolveMatrixOpVJP:
    def test_vjp_rho_d_rho_o(self):
        from neighbayes._ops import KroneckerFlowSolveMatrixOp

        n, T = 3, 2
        W = _ring_W(n)
        rng = np.random.default_rng(5)
        B_val = rng.normal(size=(n * n, T))
        rd_val = np.asarray(0.2)
        ro_val = np.asarray(-0.1)

        solve_op = KroneckerFlowSolveMatrixOp(W, n)

        def f_scalar(rd, ro, B):
            return pt.sum(solve_op(rd, ro, B))

        verify_grad(
            f_scalar,
            [rd_val, ro_val, B_val],
            rng=rng,
            eps=1e-5,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )


# ---------------------------------------------------------------------------
# Smoke test: logp compiles for sar_negbin_separable at moderate n
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SparseSARSolveOp tests
# ---------------------------------------------------------------------------


class TestSparseSARSolveOp:
    """Tests for the cross-sectional SAR sparse solve Op."""

    def test_matches_reference_solve(self):
        """SparseSARSolveOp output matches numpy.linalg.solve."""
        from neighbayes._ops import SparseSARSolveOp

        n = 20
        W = _ring_W(n)
        W_dense = W.toarray()
        rng = np.random.default_rng(42)
        b = rng.standard_normal(n)
        rho = 0.4

        # Reference: dense solve
        A_ref = np.eye(n) - rho * W_dense
        eta_ref = np.linalg.solve(A_ref, b)

        # Op: sparse solve
        op = SparseSARSolveOp(W)
        rho_pt = pt.scalar("rho")
        b_pt = pt.vector("b")
        eta_pt = op(rho_pt, b_pt)
        fn = pytensor.function([rho_pt, b_pt], eta_pt)
        eta_op = fn(np.float64(rho), b)

        np.testing.assert_allclose(eta_op, eta_ref, rtol=1e-10, atol=1e-12)

    def test_vjp_rho_and_b(self):
        """VJP (gradient) w.r.t. rho and b is numerically correct."""
        from neighbayes._ops import SparseSARSolveOp

        n = 10
        W = _ring_W(n)
        rng = np.random.default_rng(123)
        b = rng.standard_normal(n).astype(np.float64)
        rho_val = np.float64(0.3)

        op = SparseSARSolveOp(W)

        # Check gradient w.r.t. rho via finite differences
        rho_pt = pt.scalar("rho")
        b_pt = pt.vector("b")
        eta = op(rho_pt, b_pt)
        loss = eta.sum()
        grad_rho = pytensor.grad(loss, rho_pt)
        grad_b = pytensor.grad(loss, b_pt)
        fn = pytensor.function([rho_pt, b_pt], [loss, grad_rho, grad_b])
        _, grad_rho_num, grad_b_num = fn(rho_val, b)

        # Finite difference check for rho
        eps = 1e-5
        f_plus, _, _ = fn(rho_val + eps, b)
        f_minus, _, _ = fn(rho_val - eps, b)
        grad_rho_fd = (f_plus - f_minus) / (2 * eps)
        np.testing.assert_allclose(
            float(grad_rho_num), grad_rho_fd, rtol=1e-4, atol=1e-4
        )

        # Finite difference check for b
        grad_b_fd = np.zeros_like(b)
        for i in range(n):
            b_plus = b.copy()
            b_plus[i] += eps
            b_minus = b.copy()
            b_minus[i] -= eps
            f_plus_b, _, _ = fn(rho_val, b_plus)
            f_minus_b, _, _ = fn(rho_val, b_minus)
            grad_b_fd[i] = (f_plus_b - f_minus_b) / (2 * eps)
        np.testing.assert_allclose(grad_b_num, grad_b_fd, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dense_max", ["0", "512"])
def test_sar_op_solves_on_either_side_of_the_dense_threshold(monkeypatch, dense_max):
    from neighbayes._ops import SparseSARSolveOp

    monkeypatch.setenv("NEIGHBAYES_KRON_DENSE_MAX", dense_max)
    n = 8
    W = sp.csr_matrix(sp.diags(np.linspace(0.5, 1.0, n)) @ _ring_W(n))
    op = SparseSARSolveOp(W)
    b = np.linspace(1.0, 2.0, n)
    for rho in (0.25, 0.25, -0.4):
        A = np.eye(n) - rho * W.toarray()
        eta, grads = [[None]], [[None], [None]]
        op.perform(None, [rho, b], eta)
        op._vjp_op.perform(None, [rho, eta[0][0], b], grads)
        v = np.linalg.solve(A.T, b)
        np.testing.assert_allclose(eta[0][0], np.linalg.solve(A, b))
        np.testing.assert_allclose(grads[1][0], v)
        np.testing.assert_allclose(grads[0][0], v @ (W @ eta[0][0]))


class TestSparseSARSolveOpNumbaDispatch:
    def test_numba_dense_path_matches_default(self, monkeypatch):
        pytest.importorskip("numba")
        from neighbayes._ops import SparseSARSolveOp

        # Keep dense path active for this small n.
        monkeypatch.delenv("NEIGHBAYES_KRON_DENSE_MAX", raising=False)

        n = 8
        W = _ring_W(n)
        rng = np.random.default_rng(2026)
        b = rng.standard_normal(n)

        op = SparseSARSolveOp(W)
        rho = pt.scalar("rho")
        b_t = pt.vector("b")
        eta = op(rho, b_t)

        f_default = pytensor.function([rho, b_t], eta)
        f_numba = pytensor.function([rho, b_t], eta, mode="NUMBA")

        np.testing.assert_allclose(
            f_numba(0.2, b),
            f_default(0.2, b),
            atol=1e-10,
            rtol=1e-10,
        )

    def test_numba_sparse_path_has_no_pytensor_fallback_warning(self, monkeypatch):
        pytest.importorskip("numba")
        from neighbayes._ops import SparseSARSolveOp

        # Force sparse path by lowering dense threshold below n.
        monkeypatch.setenv("NEIGHBAYES_KRON_DENSE_MAX", "2")

        n = 10
        W = _ring_W(n)
        rng = np.random.default_rng(2027)
        b = rng.standard_normal(n)

        op = SparseSARSolveOp(W)
        rho = pt.scalar("rho")
        b_t = pt.vector("b")
        eta = op(rho, b_t)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f_numba = pytensor.function([rho, b_t], eta, mode="NUMBA")
            _ = f_numba(0.2, b)

        msgs = [str(w.message) for w in caught]
        assert not any("Numba will use object mode to run" in m for m in msgs)
