"""A solver for ``(I + θW) x = b``: dense LAPACK for small ``W``, sparse LU above."""

from __future__ import annotations

import os

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from .._sparse_lu import CachedSparseSolver


def _kron_dense_max() -> int:
    """Largest ``n`` for which the Ops use dense LAPACK over sparse LU."""
    try:
        return int(os.environ.get("NEIGHBAYES_KRON_DENSE_MAX", "512"))
    except (TypeError, ValueError):
        return 512


class _CachedDenseSolver:
    """:class:`CachedSparseSolver` for one small ``W``, by dense LAPACK."""

    def __init__(self, W: sp.spmatrix) -> None:
        self._W = W.toarray()
        self._held = None  # the last θ and its factorization

    def solve(self, theta, rhs: np.ndarray, transpose: bool = False) -> np.ndarray:
        """Solve ``(I + θW) x = rhs``, or with its transpose."""
        held, theta = self._held, float(theta[0])
        if held is None or held[0] != theta:
            A = np.eye(len(self._W)) + theta * self._W
            held = theta, sla.lu_factor(A, overwrite_a=True, check_finite=False)
            self._held = held
        rhs = np.asarray(rhs, dtype=np.float64)
        return sla.lu_solve(held[1], rhs, trans=int(transpose), check_finite=False)


def _dense_or_sparse_solver(W: sp.spmatrix):
    """A solver for ``(I + θW) x = b``, dense up to ``NEIGHBAYES_KRON_DENSE_MAX``."""
    n = W.shape[0]
    return (
        _CachedDenseSolver(W) if n <= _kron_dense_max() else CachedSparseSolver([W], n)
    )
