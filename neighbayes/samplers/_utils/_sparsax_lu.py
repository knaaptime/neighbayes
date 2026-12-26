"""KLU or UMFPACK: routing sparsax's non-symmetric LU by the sparsity pattern.

sparsax offers two interchangeable sparse LU backends for ``A = I − ρW`` and its
relatives: KLU (``lu_*``) and UMFPACK (``umf_*``), with the same arguments, the
same results up to rounding and the same JIT, vmap and autodiff behavior.
Neither dominates.  :func:`sparsax_lu` routes each sparsity pattern by the work
per factor entry of its factorization (:mod:`neighbayes._lu_route`), which
depends on the pattern alone, so a fixed seed reproduces the same draws.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

_BACKENDS = ("klu", "umfpack")


class SparsaxLU(NamedTuple):
    """One sparsax LU backend, as functions with the ``sparsax.lu_*`` signatures."""

    backend: str
    solve: Callable  # (Ai, Aj, Ax, b) -> x
    factor: Callable  # (Ai, Aj, Ax, n) -> token
    solve_factor: Callable  # (token, b, trans=False) -> x
    logdet: Callable  # (Ai, Aj, Ax, n) -> log|det A|
    logdet_factor: Callable  # (token) -> log|det A|


def _functions(name: str) -> SparsaxLU:
    import sparsax

    if name == "umfpack":
        return SparsaxLU(
            "umfpack",
            sparsax.umf_solve,
            sparsax.umf_factor,
            sparsax.umf_solve_factor,
            sparsax.umf_logdet,
            sparsax.umf_logdet_factor,
        )
    return SparsaxLU(
        "klu",
        sparsax.lu_solve,
        sparsax.lu_factor,
        sparsax.lu_solve_factor,
        sparsax.lu_logdet,
        sparsax.lu_logdet_factor,
    )


def _has_umfpack() -> bool:
    import sparsax

    return hasattr(sparsax, "umf_factor")


def set_sparsax_lu_cache_size(size: int) -> None:
    """Set the numeric-factor cache size of both sparsax LU backends.

    Samplers size the cache before any solver is routed, and solvers on
    different patterns within one fit may route differently, so both caps are
    set.  A cap costs no memory until factors fill it.

    Also bounds sparsax's factor tokens where supported.  A token pins its
    factor (and keeps it from being recycled), and a solver holds at most its
    latest one, so a few per cached factor suffice; a solver whose token is
    released refactors.
    """
    import sparsax

    sparsax.set_lu_cache_size(size)
    if _has_umfpack():
        sparsax.set_umf_cache_size(size)
    if hasattr(sparsax, "set_token_cache_size"):
        sparsax.set_token_cache_size(max(16, size // 2))


def sparsax_lu(Ai, Aj, n: int, *, backend: str | None = None) -> SparsaxLU:
    """Return the faster sparsax LU backend for this sparsity pattern.

    Parameters
    ----------
    Ai, Aj : array_like of int
        COO indices of the pattern that every later call will share.
    n : int
        Matrix dimension.
    backend : {"klu", "umfpack"} or None
        Pin a backend.  ``None`` defers to ``NEIGHBAYES_SPARSE_BACKEND``, which
        pins either backend by name, and otherwise routes by the pattern.

    Returns
    -------
    SparsaxLU
        The chosen backend's ``solve``, ``factor``, ``solve_factor``,
        ``logdet`` and ``logdet_factor``.

    Notes
    -----
    The route is :func:`neighbayes._lu_route.route` at its factor-and-solve
    threshold: UMFPACK when KLU's work per factor entry exceeds 66, else KLU.
    It costs one KLU factorization per pattern per process.  A misroute is
    expensive in both directions far from the threshold (UMFPACK 7× faster on
    a dense flow pattern, KLU 2× faster on a sparse KNN graph) and costs at
    most a few percent near it.
    """
    from ..._lu_route import SOLVE_THRESHOLD, pinned_backend, route

    choice = backend if backend is not None else pinned_backend()
    if choice is not None and choice not in _BACKENDS:
        raise ValueError(f"backend must be 'klu' or 'umfpack', got {choice!r}")
    if not _has_umfpack():
        return _functions("klu")
    if choice is not None:
        return _functions(choice)
    rows = np.asarray(Ai, dtype=np.int64)
    cols = np.asarray(Aj, dtype=np.int64)
    return _functions(route(rows, cols, int(n), SOLVE_THRESHOLD))


def sar_lu(*lags: sp.spmatrix) -> tuple[Callable, dict]:
    """``(lu_solve, arrays)`` for ``I − Σ_j ρ_j W_j``, whose pattern no ρ changes.

    ``arrays`` holds the COO pattern ``Ai``, ``Aj`` of ``I`` and the ``W_j``
    together and value vectors on it: ``eye``, and ``w``, one row per lag or a
    single vector for one, so that ``eye − ρ·w`` are the matrix's values.  The
    symbolic analysis is then done once per pattern.  A sweep takes the arrays
    as data and closes over ``lu_solve`` only, a module-level function with a
    stable identity, so its compiled program is reused.
    """
    import jax.numpy as jnp

    n = lags[0].shape[0]
    parts = [sp.eye(n, format="coo"), *(W.tocoo() for W in lags)]
    rows = np.concatenate([M.row for M in parts])
    cols = np.concatenate([M.col for M in parts])

    def on_pattern(i):
        """Part ``i``'s values, with explicit zeros where only others have entries."""
        values = [M.data if j == i else np.zeros(M.nnz) for j, M in enumerate(parts)]
        A = sp.coo_matrix((np.concatenate(values), (rows, cols)), shape=(n, n))
        A.sum_duplicates()  # sorts, so every value vector gets the same order
        return A

    eye = on_pattern(0)
    w = np.stack([on_pattern(i).data for i in range(1, len(parts))])
    arrays = {
        "Ai": jnp.asarray(eye.row, jnp.int32),
        "Aj": jnp.asarray(eye.col, jnp.int32),
        "eye": jnp.asarray(eye.data, jnp.float64),
        "w": jnp.asarray(w if len(lags) > 1 else w[0], jnp.float64),
    }
    return sparsax_lu(arrays["Ai"], arrays["Aj"], n).solve, arrays


def bind_sar_solve(lu_solve: Callable, arrays: dict) -> Callable:
    """``solve(rho, rhs)``: ``(I − Σ_j ρ_j W_j)⁻¹ rhs`` over :func:`sar_lu`'s arrays."""
    import jax.numpy as jnp

    def solve(rho, rhs):
        values = arrays["eye"] - jnp.dot(rho, arrays["w"])
        return lu_solve(arrays["Ai"], arrays["Aj"], values, rhs)

    return solve
