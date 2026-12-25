"""Dense LAPACK factorizations for small systems, and the choice between them."""

from __future__ import annotations

import os

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from .._sparse_lu import CachedSparseSolver

# For n in the regime that fits in memory (n^2 weights matrix), calling
# ``scipy.linalg.lu_factor`` (LAPACK ``dgetrf``) on the dense ``L_k = I - rho_k W``
# is several times faster than ``scipy.sparse.linalg.splu``: SuperLU spends
# most of its time in symbolic factorization overhead at these sizes, whereas
# ``dgetrf`` is a single BLAS-3 kernel.  The forward and adjoint passes share
# the same factorization (``lu_solve(..., trans=0)`` vs ``trans=1``), so one
# factorization per Kronecker leg covers both directions.
#
# The threshold below caps the dense path so very large problems still use
# SuperLU.  Tunable via the ``NEIGHBAYES_KRON_DENSE_MAX`` env var
# (see :mod:`neighbayes._config`).


def _kron_dense_max() -> int:
    """Largest ``n`` for which the Kronecker Ops use dense LAPACK over SuperLU."""
    try:
        return int(os.environ.get("NEIGHBAYES_KRON_DENSE_MAX", "512"))
    except (TypeError, ValueError):
        return 512


class _CachedDenseSolver:
    """:class:`CachedSparseSolver` for one small ``W``, by dense LAPACK."""

    def __init__(self, W: sp.spmatrix) -> None:
        self._W = W.toarray()
        self._held = None  # the last θ and its factorization

    def solve(self, theta, rhs: np.ndarray) -> np.ndarray:
        """Solve ``(I + θW) x = rhs``."""
        held, theta = self._held, float(theta[0])
        if held is None or held[0] != theta:
            held = theta, _DenseLU(np.eye(len(self._W)) + theta * self._W)
            self._held = held
        return held[1].solve(np.asarray(rhs, dtype=np.float64))


def _dense_or_sparse_solver(W: sp.spmatrix):
    """A solver for ``(I + θW) x = b``, dense up to ``NEIGHBAYES_KRON_DENSE_MAX``."""
    n = W.shape[0]
    return (
        _CachedDenseSolver(W) if n <= _kron_dense_max() else CachedSparseSolver([W], n)
    )


class _DenseLU:
    """Lightweight wrapper exposing the same ``solve`` API as ``SuperLU``.

    Holds a LAPACK ``(lu, piv)`` pair from :func:`scipy.linalg.lu_factor`
    and dispatches via :func:`scipy.linalg.lu_solve`.  ``trans="T"`` maps to
    LAPACK ``trans=1`` (transpose, no conjugate, real matrices).
    """

    __slots__ = ("_lu", "_piv")

    def __init__(self, A_dense: np.ndarray) -> None:
        self._lu, self._piv = sla.lu_factor(
            A_dense, overwrite_a=False, check_finite=False
        )

    def solve(self, rhs: np.ndarray, trans: str = "N") -> np.ndarray:
        t = 1 if trans == "T" else 0
        return sla.lu_solve((self._lu, self._piv), rhs, trans=t, check_finite=False)


def _factor_kron_factor(
    W_dense: np.ndarray,
    W_sparse: sp.csr_matrix,
    rho: float,
    n: int,
    I_dense: np.ndarray | None = None,
):
    """Return an LU factorization of ``I - rho * W`` using dense LAPACK when small.

    Falls back to ``scipy.sparse.linalg.splu`` for ``n > NEIGHBAYES_KRON_DENSE_MAX``.
    The returned object exposes ``.solve(rhs, trans=...)`` regardless of path.
    """
    if n <= _kron_dense_max() and W_dense is not None:
        I_ref = I_dense if I_dense is not None else np.eye(n, dtype=np.float64)
        L = I_ref - float(rho) * W_dense
        return _DenseLU(L)
    L_sparse = (
        sp.eye(n, format="csr", dtype=np.float64) - float(rho) * W_sparse
    ).tocsc()
    return sp.linalg.splu(L_sparse)
