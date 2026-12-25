r"""Sparse LU on scikit-sparse, for everything that runs without JAX.

:class:`CachedSparseSolver` solves ``(I + Σ_k θ_k W_k) x = b`` at many ``θ``,
:func:`solve_sparse` solves with one given matrix, and :func:`kron_solve_matrix`
with a Kronecker product of two.  KLU or UMFPACK does the work, by the sparsity
pattern alone (:mod:`neighbayes._lu_route`), so every run makes the same choice and
with it the same rounding.  ``NEIGHBAYES_SPARSE_BACKEND`` (``klu`` or ``umfpack``)
pins one.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from numba import njit
from sksparse.klu import KLUFactor, klu_factor
from sksparse.umfpack import UMFControl, UMFFactor

from ._lu_route import SOLVE_THRESHOLD, pinned_backend, route_matrix


def _new_factor(A: sp.csc_matrix) -> KLUFactor | UMFFactor:
    """The symbolic analysis of ``A``'s pattern, by the backend the pattern gets."""
    if (pinned_backend() or route_matrix(A, SOLVE_THRESHOLD)) == "umfpack":
        # UMFPACK refines every solve by default, which takes four times as long.
        return UMFFactor(A, control=UMFControl(ir_steps=0))
    return KLUFactor(A)


def _refactor(factor: KLUFactor | UMFFactor, A: sp.csc_matrix) -> None:
    """Factor ``A``, on ``factor``'s pattern, in place; raise if it is singular."""
    factor.factorize(A)
    if isinstance(factor, UMFFactor):
        singular = factor.nz_udiag < A.shape[0]
    else:
        singular = 0 <= factor.info.singular_col < A.shape[0]
    if singular:
        raise np.linalg.LinAlgError("the matrix is singular")


def _writable(rhs: np.ndarray) -> np.ndarray:
    """``rhs`` as float64, copied only if read-only: scikit-sparse takes no such buffer."""
    return np.require(rhs, dtype=np.float64, requirements="W")


# One factor a pattern and thread, the most recent patterns kept.
_FACTORS_KEPT = 16
_held = threading.local()


def solve_sparse(A: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
    """``A⁻¹ rhs``; ``rhs`` is (n,) or (n, m).

    A later call on the same sparsity pattern reuses the symbolic analysis.
    """
    A = sp.csc_matrix(A, dtype=np.float64)
    A.sort_indices()
    factors = _held.__dict__.setdefault("factors", OrderedDict())
    key = (pinned_backend(), A.shape, A.indptr.tobytes(), A.indices.tobytes())
    factor = factors.pop(key, None) or _new_factor(A)
    factors[key] = factor
    if len(factors) > _FACTORS_KEPT:
        factors.popitem(last=False)
    _refactor(factor, A)
    return np.asarray(factor.solve(_writable(rhs)))


def kron_solve_matrix(Lo: sp.spmatrix, Ld: sp.spmatrix, B: np.ndarray, n: int):
    r"""Solve :math:`(L_o \otimes L_d) H = B` for ``B`` of shape ``(n², k)``.

    Each column of ``B`` is :math:`\operatorname{vec}(X)` of an ``n × n`` matrix, and
    :math:`(L_o \otimes L_d)^{-1} \operatorname{vec}(X) = \operatorname{vec}(L_d^{-1} X
    L_o^{-\top})`, so two ``n × n`` factorizations solve every column.
    """
    k = B.shape[1]
    H = solve_sparse(Ld, B.reshape(n, n * k, order="F")).reshape(n, n, k, order="F")
    H = solve_sparse(Lo, H.transpose(2, 0, 1).reshape(k * n, n).T)
    H = H.reshape(n, n, k, order="F").transpose(1, 0, 2)
    return np.asarray(H.reshape(n * n, k, order="F"))


class _Pencil:
    r"""``I + Σ_k θ_k W_k`` as one CSC matrix, its values rewritten for each ``θ``.

    The pattern is the union of the terms' and never changes, so a symbolic
    analysis stays valid at every ``θ``, including those (``θ = 0``) where sparse
    arithmetic would drop entries.
    """

    def __init__(self, weight_matrices, n: int):
        n = int(n)
        terms = [sp.identity(n, format="csc")]
        terms += [
            sp.csc_matrix(W, dtype=np.float64, copy=True) for W in weight_matrices
        ]
        if any(M.shape != (n, n) for M in terms):
            raise ValueError(f"every weight matrix must have shape ({n}, {n})")

        def keys(M):
            M.sum_duplicates()
            return np.repeat(np.arange(n), np.diff(M.indptr)) * n + M.indices

        pattern = sp.csc_matrix((n, n))
        for M in terms:
            pattern += sp.csc_matrix((np.ones(M.nnz), M.indices, M.indptr), (n, n))
        slots = keys(pattern)
        values = np.zeros((len(terms), slots.size))
        for row, M in zip(values, terms):
            row[np.searchsorted(slots, keys(M))] = M.data
        self._matrix = pattern
        self._identity, self._weights = values[0], values[1:]

    def at(self, theta) -> sp.csc_matrix:
        """The matrix at ``theta``, valid until the next call."""
        self._matrix.data[:] = self._identity + np.dot(theta, self._weights)
        return self._matrix

    def coo(self) -> tuple[np.ndarray, ...]:
        """``(rows, cols, I, W_1, W_2, ...)``: each term's values at the entries."""
        cols = np.repeat(np.arange(self._matrix.shape[0]), np.diff(self._matrix.indptr))
        return self._matrix.indices, cols, self._identity, *self._weights


class CachedSparseSolver:
    r"""Solve ``A(θ) x = b``, ``A(θ) = I + Σ_k θ_k W_k``, by sparse LU at many ``θ``.

    KLU or UMFPACK, routed by the sparsity pattern (:mod:`neighbayes._lu_route`)
    or pinned by ``NEIGHBAYES_SPARSE_BACKEND``.  The symbolic analysis is done
    once; each new ``θ`` costs a numeric factorization, and a repeated one costs
    nothing.  A singular ``A(θ)`` raises ``LinAlgError``.

    Parameters
    ----------
    weight_matrices : list of scipy.sparse matrices, each (n, n)
    n : int

    Examples
    --------
    ::

        solver = CachedSparseSolver([W], n)
        x = solver.solve([-rho], b)              # (I - rho W) x = b
        flow = CachedSparseSolver([Wd, Wo, Ww], N)
        x = flow.solve([-rho_d, -rho_o, -rho_w], b)
    """

    def __init__(self, weight_matrices, n):
        self.n = int(n)
        self._A = _Pencil(weight_matrices, self.n)
        self._factor = None
        self._theta = None
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        """Pickle without the factor, which is C state; it is rebuilt on use."""
        state = {**self.__dict__, "_factor": None, "_theta": None}
        del state["_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__ = {**state, "_lock": threading.Lock()}

    def factorize(self, theta) -> CachedSparseSolver:
        """Factor ``A(θ)`` for :meth:`solve_factored` and :meth:`logdet`."""
        theta = tuple(float(t) for t in theta)
        if theta != self._theta:
            self._theta = None
            A = self._A.at(theta)
            if self._factor is None:
                self._factor = _new_factor(A)
            _refactor(self._factor, A)
            self._theta = theta
        return self

    def solve_factored(self, rhs) -> np.ndarray:
        """Solve against the last :meth:`factorize`; ``rhs`` is (n,) or (n, m)."""
        if self._theta is None:
            raise RuntimeError("factorize() must be called before solve_factored()")
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.n:
            raise ValueError(f"rhs must have {self.n} rows, got shape {rhs.shape}")
        return np.asarray(self._factor.solve(_writable(rhs)))

    def solve(self, theta, rhs) -> np.ndarray:
        """Solve ``A(θ) x = rhs``; ``rhs`` is (n,) or (n, m).

        The one method that threads may share.
        """
        with self._lock:
            return self.factorize(theta).solve_factored(rhs)

    def solve_batch(self, theta, rhs) -> np.ndarray:
        """Solve ``A(θ_b) X_b = B_b``: ``theta`` is (B, K), ``rhs`` (B, n, m)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        rhs = np.asarray(rhs, dtype=np.float64)
        B = theta.shape[0]
        if rhs.ndim != 3 or rhs.shape[:2] != (B, self.n):
            raise ValueError(
                f"rhs must be ({B}, {self.n}, m) for {B} coefficients, got {rhs.shape}"
            )
        out = np.empty(rhs.shape)
        for b in range(B):
            out[b] = self.solve(theta[b], rhs[b])
        return out

    def logdet(self) -> float:
        r"""``log|det A(θ)|`` from the held factor."""
        from ._logdet._aaa import _lu_logdet_from_factor, _umf_logdet_from_factor

        if self._theta is None:
            raise RuntimeError("factorize() must be called before logdet()")
        if isinstance(self._factor, UMFFactor):
            return _umf_logdet_from_factor(self._factor)
        return _lu_logdet_from_factor(self._factor)

    def triangles(self, theta) -> _Triangles:
        """The factors of ``A(θ)`` as plain arrays, for solves on several threads."""
        self.factorize(theta)
        factor = self._factor
        umfpack = isinstance(factor, UMFFactor)
        if not umfpack:  # one block, so that L U is the whole matrix
            factor = klu_factor(self._A.at(self._theta), btf=False)
        L, U = sp.csc_matrix(factor.L), sp.csc_matrix(factor.U)
        L.sort_indices()
        U.sort_indices()
        rows = np.asarray(factor.perm_r)
        scale = np.ones(self.n) if factor.rscale is None else np.asarray(factor.rscale)
        # UMFPACK scales the rows of A, KLU those of the permuted A.
        scale = scale[rows] if umfpack else scale
        return _Triangles(L, U, rows, np.asarray(factor.perm_c), scale)


class _Triangles(NamedTuple):
    """``L U = scale * A[rows][:, cols]``."""

    L: sp.csc_matrix
    U: sp.csc_matrix
    rows: np.ndarray
    cols: np.ndarray
    scale: np.ndarray

    def inverse_columns(self, a: int, b: int) -> np.ndarray:
        """Columns ``a:b`` of ``A⁻¹``, ``(n, b - a)``."""
        L, U = self.L, self.U
        X = np.zeros((self.rows.size, b - a))
        at = np.flatnonzero((self.rows >= a) & (self.rows < b))
        X[at, self.rows[at] - a] = self.scale[at]
        _solve_triangles(L.indptr, L.indices, L.data, U.indptr, U.indices, U.data, X)
        out = np.empty_like(X)
        out[self.cols] = X
        return out


@njit(cache=True, nogil=True)
def _solve_triangles(Lp, Li, Lx, Up, Ui, Ux, X):
    """``X <- U⁻¹ L⁻¹ X``: ``L``'s unit diagonal leads its columns, ``U``'s ends them."""
    n, m = X.shape
    for j in range(n):
        for p in range(Lp[j] + 1, Lp[j + 1]):
            i, v = Li[p], Lx[p]
            for c in range(m):
                X[i, c] -= v * X[j, c]
    for j in range(n - 1, -1, -1):
        last = Up[j + 1] - 1
        for c in range(m):
            X[j, c] /= Ux[last]
        for p in range(Up[j], last):
            i, v = Ui[p], Ux[p]
            for c in range(m):
                X[i, c] -= v * X[j, c]
