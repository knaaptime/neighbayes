"""PyTensor Ops for the SAR reduced form ``(I - rho W)^{-1}`` and its VJP."""

from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp
from pytensor.graph.basic import Apply

from ._backend import _dense_or_sparse_solver, _kron_dense_max
from ._instrument import _op_id_counter


class _SparseSARVJPOp(pt.Op):
    r"""Vector-Jacobian product for :class:`SparseSARSolveOp`.

    With :math:`\eta` the solution and :math:`g = \partial L/\partial \eta`, the
    adjoint solution :math:`v = (I - \rho W)^{-\top} g` is the gradient in :math:`b`,
    and :math:`\partial L/\partial \rho = v^\top W \eta`.  ``solver`` is the forward
    Op's.
    """

    __props__ = ("_op_id",)

    def __init__(self, W: sp.csr_matrix, solver, eigendecomposition=None) -> None:
        self._W = W
        self._n = W.shape[0]
        self._W_dense = W.toarray() if self._n <= _kron_dense_max() else None
        self._eigendecomposition = eigendecomposition
        self._solver = solver
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho, eta, g):
        inputs = [pt.as_tensor_variable(x) for x in (rho, eta, g)]
        return Apply(self, inputs, [pt.dscalar(), pt.dvector()])

    def perform(self, node, inputs, outputs):
        rho, eta, g = inputs
        v = self._solver.solve([-rho], g, transpose=True)
        outputs[0][0] = np.asarray(v @ (self._W @ eta))
        outputs[1][0] = v

    def infer_shape(self, node, input_shapes):
        return [(), input_shapes[1]]

    def pullback(self, inputs, outputs, output_grads):
        # NUTS needs no second-order gradients.
        return [pt.zeros_like(inp) for inp in inputs]


class SparseSARSolveOp(pt.Op):
    r"""Differentiable sparse solve :math:`\eta = (I - \rho W)^{-1} b`.

    This Op is used by :class:`~neighbayes.models.sar_negbin.SARNegBin`
    to embed the SAR-in-mean reduced form on the **log-mean** of a
    Negative Binomial observation model:

    .. math::

        \eta &= (I - \rho W)^{-1} X\beta \\
        \mu_i &= \exp(\eta_i) \\
        y_i &\sim \operatorname{NegBin}(\mu_i, \alpha)

    Gradient derivation
    -------------------
    For a scalar loss :math:`L`, implicit differentiation of
    :math:`(I - \rho W)\eta = b` gives:

    .. math::

        \frac{\partial L}{\partial \rho}
        = g^\top \frac{\partial \eta}{\partial \rho}
        = g^\top (I - \rho W)^{-1} W \eta
        = v^\top W \eta

    .. math::

        \frac{\partial L}{\partial b}
        = g^\top (I - \rho W)^{-1}
        = v

    where :math:`v = (I - \rho W^\top)^{-1} g` is the **adjoint solution**
    and :math:`g = \partial L / \partial \eta` is the upstream gradient.

    Both solves use one factorization, dense LAPACK up to
    ``NEIGHBAYES_KRON_DENSE_MAX`` units and sparse LU above.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix, shape (n, n)
        Row-standardized spatial weight matrix.

    Examples
    --------
    >>> from neighbayes._ops import SparseSARSolveOp
    >>> import pytensor.tensor as pt, pytensor
    >>> op = SparseSARSolveOp(W_csr)
    >>> rho = pt.scalar("rho")
    >>> b = pt.vector("b")
    >>> eta = op(rho, b)
    >>> fn = pytensor.function([rho, b], eta)
    """

    __props__ = ("_op_id",)

    def __init__(self, W: sp.csr_matrix, eigendecomposition=None) -> None:
        self._W = W.tocsr().astype(np.float64)
        self._n = W.shape[0]
        self._W_dense = W.toarray() if self._n <= _kron_dense_max() else None
        # Shared eigendecomposition cache (eigs, V, Vinv) in complex128,
        # consumed from the model's _W_eigendecomposition property.
        # When provided, _build_eigen_sar_paths reuses it instead of
        # computing its own decomposition.
        self._eigendecomposition = eigendecomposition
        self._solver = _dense_or_sparse_solver(self._W)
        self._vjp_op = _SparseSARVJPOp(self._W, self._solver, eigendecomposition)
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho, b):
        inputs = [pt.as_tensor_variable(x) for x in (rho, b)]
        return Apply(self, inputs, [pt.dvector()])

    def perform(self, node, inputs, outputs):
        rho, b = inputs
        outputs[0][0] = self._solver.solve([-rho], b)

    def infer_shape(self, node, input_shapes):
        return [input_shapes[1]]

    def pullback(self, inputs, outputs, output_grads):
        return self._vjp_op(inputs[0], outputs[0], output_grads[0])
