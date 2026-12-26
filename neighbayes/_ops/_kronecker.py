r"""PyTensor Ops for the separable spatial-flow solve and its VJP.

When :math:`\rho_w = -\rho_d \rho_o`, the flow filter factors as
:math:`A = L_o \otimes L_d` with :math:`L_k = I_n - \rho_k W`, so everything stays
in :math:`n \times n` space and no :math:`n^2 \times n^2` matrix is formed.
"""

from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp
from pytensor.graph.basic import Apply

from .._sparse_lu import kron_solve
from ._backend import _dense_or_sparse_solver, _kron_dense_max
from ._instrument import _op_id_counter


class _KroneckerSolver:
    r"""Solve with :math:`L_o \otimes L_d`, or its transpose, one factorization each."""

    def __init__(self, W: sp.csr_matrix) -> None:
        self._d = _dense_or_sparse_solver(W)
        self._o = _dense_or_sparse_solver(W)

    def solve(self, rho_d, rho_o, B: np.ndarray, transpose: bool = False):
        """``(L_o ⊗ L_d)⁻¹ B``, or ``(L_o ⊗ L_d)⁻ᵀ B``, in the shape of ``B``."""
        H = kron_solve(
            lambda R: self._o.solve([-rho_o], R, transpose),
            lambda R: self._d.solve([-rho_d], R, transpose),
            np.asarray(B, dtype=np.float64).reshape(len(B), -1),
        )
        return H.reshape(np.shape(B))


class _KroneckerFlowVJPOp(pt.Op):
    r"""Vector-Jacobian product for :class:`KroneckerFlowSolveOp`.

    With :math:`\eta` the solution and :math:`g = \partial L/\partial \eta`, the
    adjoint solution :math:`v = (L_o \otimes L_d)^{-\top} g` is the gradient in
    :math:`b`.  From :math:`\partial A/\partial\rho_d = -L_o \otimes W`,
    :math:`\partial A/\partial\rho_o = -W \otimes L_d` and
    :math:`(B \otimes C)\operatorname{vec}(H) = \operatorname{vec}(C H B^\top)`,

    .. math::

        \frac{\partial L}{\partial \rho_d}
        = \sum_{ij}(H_v)_{ij}\,(W H_\eta L_o^\top)_{ij}, \qquad
        \frac{\partial L}{\partial \rho_o}
        = \sum_{ij}(H_v)_{ij}\,(L_d H_\eta W^\top)_{ij},

    where :math:`H_x` is :math:`x` as an :math:`n \times n` matrix, column-major.
    A matrix right-hand side sums these over its columns.
    """

    __props__ = ("_op_id",)
    _solution_type = staticmethod(pt.dvector)

    def __init__(self, W: sp.csr_matrix, solver: _KroneckerSolver) -> None:
        self._W = W
        self._n = W.shape[0]
        self._W_dense = W.toarray() if self._n <= _kron_dense_max() else None
        self._solver = solver
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho_d, rho_o, eta, g):
        inputs = [pt.as_tensor_variable(x) for x in (rho_d, rho_o, eta, g)]
        return Apply(self, inputs, [pt.dscalar(), pt.dscalar(), self._solution_type()])

    def perform(self, node, inputs, outputs):
        rho_d, rho_o, eta, g = inputs
        n, W = self._n, self._W
        v = self._solver.solve(rho_d, rho_o, g, transpose=True)

        def left(M, H):
            return (M @ H.reshape(n, -1)).reshape(H.shape)

        def swap(H):  # each column's matrix transposed
            return H.transpose(1, 0, 2)

        H_eta = np.reshape(eta, (n, n, -1), order="F")
        V = swap(np.reshape(v, (n, n, -1), order="F"))
        W_H = left(W, H_eta)
        # Σ V ⊙ (X Mᵀ) = Σ Vᵀ ⊙ (M Xᵀ), which keeps the sparse matrix on the left.
        W_H_Lo = swap(W_H) - rho_o * left(W, swap(W_H))
        Ld_H_W = left(W, swap(H_eta - rho_d * W_H))
        outputs[0][0] = np.asarray(np.sum(V * W_H_Lo))
        outputs[1][0] = np.asarray(np.sum(V * Ld_H_W))
        outputs[2][0] = v

    def infer_shape(self, node, input_shapes):
        return [(), (), input_shapes[2]]

    def pullback(self, inputs, outputs, output_grads):
        # NUTS needs no second-order gradients.
        return [pt.zeros_like(inp) for inp in inputs]


class KroneckerFlowSolveOp(pt.Op):
    r"""Differentiable solve :math:`\eta = (L_o \otimes L_d)^{-1} b` for separable flows.

    By :math:`(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)`
    the solve is :math:`L_d H L_o^\top = \operatorname{mat}(b)`, column-major: one
    solve with :math:`L_d` and one with :math:`L_o`, each with :math:`n` right-hand
    sides.  The gradient (:class:`_KroneckerFlowVJPOp`) reuses both factorizations,
    so a gradient evaluation costs two :math:`n \times n` factorizations, where
    :class:`SparseFlowSolveOp` needs one of an :math:`n^2 \times n^2` matrix.

    ``rho_w`` is not an input: the caller declares ``rho_w = -rho_d * rho_o`` as a
    ``Deterministic`` for the trace.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix, shape (n, n)
        Row-standardized spatial weights on the *n* units.
    n : int
        Number of spatial units.
    """

    __props__ = ("_op_id",)
    _solution_type = staticmethod(pt.dvector)
    _vjp_type = _KroneckerFlowVJPOp

    def __init__(self, W: sp.csr_matrix, n: int) -> None:
        self._W = W.tocsr().astype(np.float64)
        self._n = n
        self._W_dense = self._W.toarray() if n <= _kron_dense_max() else None
        self._solver = _KroneckerSolver(self._W)
        self._vjp_op = self._vjp_type(self._W, self._solver)
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho_d, rho_o, b):
        inputs = [pt.as_tensor_variable(x) for x in (rho_d, rho_o, b)]
        return Apply(self, inputs, [self._solution_type()])

    def perform(self, node, inputs, outputs):
        rho_d, rho_o, b = inputs
        outputs[0][0] = self._solver.solve(rho_d, rho_o, b)

    def infer_shape(self, node, input_shapes):
        return [input_shapes[2]]

    def pullback(self, inputs, outputs, output_grads):
        rho_d, rho_o, _ = inputs
        return self._vjp_op(rho_d, rho_o, outputs[0], output_grads[0])


class _KroneckerFlowVJPMatrixOp(_KroneckerFlowVJPOp):
    """:class:`_KroneckerFlowVJPOp` for :class:`KroneckerFlowSolveMatrixOp`."""

    _solution_type = staticmethod(pt.dmatrix)


class KroneckerFlowSolveMatrixOp(KroneckerFlowSolveOp):
    r""":class:`KroneckerFlowSolveOp` for ``B`` of shape ``(n², T)``, one column a
    period.  The same two factorizations serve all :math:`T` columns."""

    _solution_type = staticmethod(pt.dmatrix)
    _vjp_type = _KroneckerFlowVJPMatrixOp
