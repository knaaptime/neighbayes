"""PyTensor Ops for spatial-flow ``(I - rho W)^{-1}`` solves (vector and matrix RHS)."""

from __future__ import annotations

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp
from pytensor.graph.basic import Apply

from .._sparse_lu import CachedSparseSolver
from ._instrument import _op_id_counter


class _SparseFlowVJPOp(pt.Op):
    r"""Vector-Jacobian product for :class:`SparseFlowSolveOp`.

    With :math:`\eta` the solution and :math:`g = \partial L/\partial \eta`, the
    adjoint solution :math:`v = A^{-\top} g` is the gradient in :math:`b`, and
    :math:`\partial L/\partial \rho_k = v^\top W_k \eta`.  A matrix right-hand side
    sums these over its columns.  ``solver`` is the forward Op's.
    """

    __props__ = ("_op_id",)
    _solution_type = staticmethod(pt.dvector)

    def __init__(self, weights: tuple, solver: CachedSparseSolver) -> None:
        self._weights = weights
        self._solver = solver
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho_d, rho_o, rho_w, eta, g):
        inputs = [pt.as_tensor_variable(x) for x in (rho_d, rho_o, rho_w, eta, g)]
        outputs = [pt.dscalar(), pt.dscalar(), pt.dscalar(), self._solution_type()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, outputs):
        *rhos, eta, g = inputs
        v = self._solver.solve([-r for r in rhos], g, transpose=True)
        for out, W in zip(outputs, self._weights):
            out[0] = np.asarray(np.sum(v * (W @ eta)))
        outputs[3][0] = v

    def infer_shape(self, node, input_shapes):
        return [(), (), (), input_shapes[3]]

    def pullback(self, inputs, outputs, output_grads):
        # NUTS needs no second-order gradients.
        return [pt.zeros_like(inp) for inp in inputs]


class SparseFlowSolveOp(pt.Op):
    r"""Differentiable sparse solve :math:`\eta = A(\rho)^{-1} b`.

    .. math::

        A(\rho_d, \rho_o, \rho_w)
        = I_N - \rho_d W_d - \rho_o W_o - \rho_w W_w

    where :math:`W_d = I_n \otimes W`, :math:`W_o = W \otimes I_n`,
    :math:`W_w = W \otimes W` are the Kronecker-product flow weight matrices
    and :math:`N = n^2`.  It puts the spatial filter on the log-mean of a count
    model, :math:`\eta = A^{-1} X\beta`,
    :math:`y_{ij} \sim \operatorname{NegBin}(e^{\eta_{ij}}, \alpha)`.

    Differentiating :math:`A\eta = b` gives :math:`d\eta = A^{-1}(db - dA\, \eta)`,
    so with :math:`g = \partial L/\partial\eta` and :math:`v = A^{-\top} g`,

    .. math::

        \frac{\partial L}{\partial \rho_k} = v^\top W_k \eta, \qquad
        \frac{\partial L}{\partial b} = v.

    :class:`_SparseFlowVJPOp` solves with the transpose of the same factorization,
    so a gradient evaluation costs one sparse LU, two solves and three products.

    Parameters
    ----------
    Wd, Wo, Ww : scipy.sparse.csr_matrix, shape (N, N)
        Destination, origin and origin–destination weights.

    Examples
    --------
    >>> from neighbayes._ops import SparseFlowSolveOp
    >>> from neighbayes.graph import flow_weight_matrices
    >>> import pytensor.tensor as pt, pytensor
    >>> wms = flow_weight_matrices(G)
    >>> op = SparseFlowSolveOp(wms["destination"], wms["origin"], wms["od"])
    >>> rho_d, rho_o, rho_w = pt.scalars("rho_d", "rho_o", "rho_w")
    >>> b = pt.vector("b")
    >>> eta = op(rho_d, rho_o, rho_w, b)
    >>> fn = pytensor.function([rho_d, rho_o, rho_w, b], eta)
    """

    __props__ = ("_op_id",)
    _solution_type = staticmethod(pt.dvector)
    _vjp_type = _SparseFlowVJPOp

    def __init__(self, Wd: sp.csr_matrix, Wo: sp.csr_matrix, Ww: sp.csr_matrix) -> None:
        weights = tuple(W.tocsr().astype(np.float64) for W in (Wd, Wo, Ww))
        self._solver = CachedSparseSolver(weights, Wd.shape[0])
        self._vjp_op = self._vjp_type(weights, self._solver)
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho_d, rho_o, rho_w, b):
        inputs = [pt.as_tensor_variable(x) for x in (rho_d, rho_o, rho_w, b)]
        return Apply(self, inputs, [self._solution_type()])

    def perform(self, node, inputs, outputs):
        *rhos, b = inputs
        outputs[0][0] = self._solver.solve([-r for r in rhos], b)

    def infer_shape(self, node, input_shapes):
        return [input_shapes[3]]

    def pullback(self, inputs, outputs, output_grads):
        *rhos, _ = inputs
        return self._vjp_op(*rhos, outputs[0], output_grads[0])


class _SparseFlowVJPMatrixOp(_SparseFlowVJPOp):
    """:class:`_SparseFlowVJPOp` for :class:`SparseFlowSolveMatrixOp`."""

    _solution_type = staticmethod(pt.dmatrix)


class SparseFlowSolveMatrixOp(SparseFlowSolveOp):
    r""":class:`SparseFlowSolveOp` for ``B`` of shape ``(N, T)``, one column a period.
    The same factorization serves all :math:`T` columns."""

    _solution_type = staticmethod(pt.dmatrix)
    _vjp_type = _SparseFlowVJPMatrixOp


class FlowLogdetOp(pt.Op):
    r"""Differentiable unrestricted flow log-determinant :math:`\log|A(\rho)|`.

    Wraps an exact value-and-gradient evaluator such as
    :class:`~neighbayes._logdet._flow_kron_traces.FlowKronTraceLogdet` for
    :math:`A = I_N - \rho_d W_d - \rho_o W_o - \rho_w W_w`.  The single
    ``perform`` returns the value and the three partial derivatives; the
    pullback scales the latter by the upstream gradient.  Outside the region
    where the evaluator converges the system is at or past the stability wall,
    so the value is :math:`-\infty` (the limit of :math:`\log|A|` there) and
    the proposal is rejected.

    Parameters
    ----------
    logdet : callable
        ``logdet(rho_d, rho_o, rho_w) -> (value, grad)`` with ``grad`` ordered
        ``(d, o, w)``.
    """

    __props__ = ("_op_id",)

    def __init__(self, logdet) -> None:
        self._logdet = logdet
        self._op_id = next(_op_id_counter)
        super().__init__()

    def make_node(self, rho_d, rho_o, rho_w):
        inputs = [
            pt.as_tensor_variable(r, dtype="float64") for r in (rho_d, rho_o, rho_w)
        ]
        return Apply(self, inputs, [pt.dscalar(), pt.dvector()])

    def perform(self, node, inputs, outputs):
        try:
            value, grad = self._logdet(*(float(r) for r in inputs))
        except ValueError:
            value, grad = -np.inf, np.zeros(3)
        outputs[0][0] = np.asarray(value, dtype=np.float64)
        outputs[1][0] = np.asarray(grad, dtype=np.float64).reshape(3)

    def infer_shape(self, node, input_shapes):
        return [(), (3,)]

    def pullback(self, inputs, outputs, output_grads):
        g_value = output_grads[0]
        grad = outputs[1]
        # The gradient output is only consumed by this pullback; NUTS needs
        # first derivatives, so its own cotangent is not propagated.
        return [g_value * grad[k] for k in range(3)]
