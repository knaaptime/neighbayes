"""Standalone Kronecker solve utilities (no PyMC dependency)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ._backend import _solve_sparse_matrix


def kron_solve_matrix(
    Lo: sp.csr_matrix,
    Ld: sp.csr_matrix,
    B: np.ndarray,
    n: int,
) -> np.ndarray:
    r"""Solve :math:`(L_o \otimes L_d)\,H = B` for a matrix RHS via batched two-step solve.

    Solves all *k* columns of *B* simultaneously, using a single :math:`L_d` factorization
    and a single :math:`L_o^\top` factorization (both of size :math:`n \times n`).

    Parameters
    ----------
    Lo, Ld : scipy.sparse.csr_matrix, shape (n, n)
    B : ndarray, shape (N, k) where :math:`N = n^2`
    n : int

    Returns
    -------
    H : ndarray, shape (N, k)
    """
    k = B.shape[1]
    R = B.reshape(n, n * k, order="F")
    Hp = _solve_sparse_matrix(Ld, R)
    Hp3 = Hp.reshape(n, n, k, order="F")
    RHS2 = Hp3.transpose(2, 0, 1).reshape(k * n, n).T
    Z_h = _solve_sparse_matrix(Lo, RHS2)
    Z3 = Z_h.reshape(n, n, k, order="F")
    return np.asarray(
        Z3.transpose(1, 0, 2).reshape(n * n, k, order="F"), dtype=np.float64
    )
