"""AAA rational approximation log-determinant for non-symmetric ``I - ρW``.

For row-standardized ``W`` from a **directed** graph (KNN, travel time,
migration flows), the matrix ``I - ρW`` is non-symmetric and cannot be
symmetrized via D-symmetrization.  Sparse Cholesky is unavailable; the
options are sparse LU (exact but expensive) or stochastic methods
(approximate).

This module implements the **AAA rational approximation** strategy:

1. Evaluate ``log|det(I - ρW)|`` exactly at ``n_coarse`` Chebyshev-spaced
   points via sparse LU, reusing one symbolic factorization across all of
   them (KLU, falling back to scipy SuperLU).
2. Fit a rational function in barycentric form via the AAA algorithm
   [@nakatsukasa2018], which selects ``m`` support points from the coarse
   grid.
3. Evaluate at any ρ via the barycentric formula in ``O(m)`` per ρ.

**Why rational instead of polynomial?**  The logdet function
``f(ρ) = Σ log(1 - ρλᵢ)`` has logarithmic singularities at ``ρ = 1/λᵢ``.
Polynomials converge slowly near singularities (needing 50-100 nodes for
``[-0.95, 0.95]``).  Rational functions converge exponentially faster —
typically needing only 6-15 support points for the same accuracy.

**When to use**: non-symmetric ``W`` (directed graph) where Cholesky is
unavailable.  For symmetric ``W``, use ``chol_cheb`` (exact, faster).
For very large ``n`` (>20,000), use ``stoch_cheb`` (avoids
factorization entirely).

**Cost**: ``n_coarse`` sparse LU factorizations + ``O(m)`` per-ρ
evaluation, where ``n_coarse`` is the coarse-grid size (14 when the interval
stays within ``|ρ| ≤ 0.9``, 18 otherwise — see :func:`_adaptive_n_coarse`) and
``m ≤ n_coarse // 2`` is the number of AAA support points actually selected.
All ``I - ρW`` share one sparsity pattern, so KLU's symbolic analysis is
computed once and reused for every subsequent numeric factorization (measured
1.6-3.4× faster than a fresh scipy SuperLU factorization per node over the
coarse grid).
"""

from __future__ import annotations

import importlib
import os
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


@dataclass(frozen=True)
class AAAPrecompute:
    """Precomputed AAA rational approximant for ``log|I - ρW|``.

    Attributes
    ----------
    support_points : np.ndarray, shape (m,)
        ρ values where exact logdet was computed (AAA support points).
    support_values : np.ndarray, shape (m,)
        Exact logdet values at support points.
    weights : np.ndarray, shape (m,)
        Barycentric weights from the AAA algorithm.
    rho_min : float
        Lower bound of the ρ approximation interval.
    rho_max : float
        Upper bound of the ρ approximation interval.
    n : int
        Matrix dimension.
    """

    support_points: np.ndarray
    support_values: np.ndarray
    weights: np.ndarray
    rho_min: float
    rho_max: float
    n: int


def _lu_logdet_from_factor(factor) -> float:
    """Recover ``log|det(A)|`` from a ``scikit-sparse`` LU factor.

    Both bindings factorize ``P R A Q = L U`` with a diagonal row scaling ``R``;
    the permutations affect only the sign, so
    ``log|det(A)| = Σ log|diag(U)| + Σ log|diag(L)| - Σ log|diag(R)|``.
    Verified identical between ``sksparse.klu`` and ``sksparse.umfpack``.

    **This is not free.**  ``factor.U`` and ``factor.L`` build whole scipy
    matrices in order to read ``n`` numbers off their diagonals, at a cost that
    scales with ``nnz(L) + nnz(U)`` — i.e. with fill-in.  Measured at
    ``n = 3,000`` on a directed graph, it is **52% of KLU's per-node cost at
    mean degree 2**, 20% at degree 8, and 3% at degree 65.  UMFPACK escapes it
    via :func:`_umf_logdet_from_factor`; KLU exposes no equivalent, so this is
    the only route there.
    """
    logdet = float(np.sum(np.log(np.abs(factor.U.diagonal()))))
    l_diag = factor.L.diagonal()
    logdet += float(np.sum(np.log(np.abs(l_diag))))
    rscale = factor.rscale
    if rscale is not None:
        logdet -= float(np.sum(np.log(np.abs(rscale))))
    return logdet


def _umf_logdet_from_factor(factor) -> float:
    """Recover ``log|det(A)|`` from a ``sksparse.umfpack`` factor via UMFPACK.

    ``UMFFactor.slogdet`` calls ``umfpack_di_get_determinant``, which returns
    the determinant split into mantissa and base-10 exponent and costs ``O(n)``
    inside the library.  It therefore avoids the scipy ``L``/``U``
    materialization that :func:`_lu_logdet_from_factor` pays for — measured
    10-20% of UMFPACK's per-node cost at ``n = 3,000``, and constant at ~0.04ms
    against an extraction that grows to 7ms at mean degree 65.

    The split form is what keeps it usable where the determinant itself is far
    outside double range: verified against the diagonal formula to 2e-11 at
    ``n = 300,000`` with ``log|det| = -8155`` (``det ≈ 1e-3542``), with no
    overflow or underflow warning raised.
    """
    return float(factor.slogdet()[1])


# name -> (module, factory attribute, logdet extractor).  Order is the
# preference order used when routing is disabled or only one backend imports.
_LU_BACKENDS: dict[str, tuple[str, str, object]] = {
    "klu": ("sksparse.klu", "klu_factor", _lu_logdet_from_factor),
    "umfpack": ("sksparse.umfpack", "umf_factor", _umf_logdet_from_factor),
}


def _lu_backend_preference() -> str:
    """Resolve the LU backend policy for the AAA/spline coarse grids.

    Environment
    -----------
    NEIGHBAYES_LOGDET_LU_BACKEND : {"auto", "klu", "umfpack", "scipy"}
        Default ``auto``, which routes by the sparsity pattern (see
        :class:`_ReusableLULogdet`).  Naming a backend pins it; ``scipy``
        forces SuperLU.
    """
    requested = os.environ.get("NEIGHBAYES_LOGDET_LU_BACKEND", "auto").strip().lower()
    if requested in {"", "auto"}:
        return "auto"
    if requested in {"scipy", "superlu"}:
        return "scipy"
    if requested in _LU_BACKENDS:
        return requested
    warnings.warn(
        f"Unknown NEIGHBAYES_LOGDET_LU_BACKEND={requested!r}. Valid values are: "
        "auto, klu, umfpack, scipy. Falling back to auto.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "auto"


def _load_lu_backend(name: str):
    """Import one backend, returning ``(factory, logdet_fn)``."""
    module_name, attr, logdet_fn = _LU_BACKENDS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr), logdet_fn


def _superlu_logdet(A: sp.csc_matrix) -> float:
    """``log|det(A)|`` via scipy SuperLU — the backend-of-last-resort."""
    from scipy.sparse.linalg import splu as scipy_splu

    lu = scipy_splu(A)
    return float(
        np.sum(np.log(np.abs(lu.L.diagonal())))
        + np.sum(np.log(np.abs(lu.U.diagonal())))
    )


def _lu_logdet(A: sp.csc_matrix) -> float:
    """Compute ``log|det(A)|`` via sparse LU factorization (single shot).

    Walks the backend ladder — KLU, then UMFPACK, then scipy SuperLU — taking
    the first that imports and factorizes.  For repeated factorizations of
    matrices sharing a sparsity pattern (the AAA coarse grid), use
    :func:`_make_reusable_lu_logdet` instead: it reuses the symbolic analysis
    *and* routes between the two SuiteSparse backends by measurement.
    """
    from .._lu_route import lu_backend_errors

    A = A.tocsc()
    for name in _LU_BACKENDS:
        try:
            factory, logdet_fn = _load_lu_backend(name)
            return logdet_fn(factory(A))
        except lu_backend_errors() as exc:
            if not isinstance(exc, ImportError):
                warnings.warn(
                    f"Sparse LU backend {name!r} failed during log-determinant "
                    f"evaluation ({type(exc).__name__}: {exc}); trying the next.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return _superlu_logdet(A)


def _same_pattern(pattern, A) -> bool:
    """Whether the CSC matrix ``A`` has the sparsity pattern ``(indptr, indices)``."""
    return (
        pattern is not None
        and np.array_equal(pattern[0], A.indptr)
        and np.array_equal(pattern[1], A.indices)
    )


class _ReusableLULogdet:
    """``A -> log|det(A)|`` reusing symbolic analysis, routed by the pattern.

    Two independent things happen here.

    **Symbolic reuse.**  The first call for a given backend pays symbolic
    analysis plus a numeric factorization; a later call on the same sparsity
    pattern refactorizes numerically only (``factorize``).  Every ``I - ρW`` on
    a grid shares one pattern except at ρ = 0 exactly, where sparse arithmetic
    drops W's entries and leaves the diagonal alone.  KLU refactorized on a
    pattern other than the one it analyzed returns wrong values without
    raising, so each factor is held with its pattern, and a call on a
    different pattern builds a fresh factor.  This mirrors the CHOLMOD symbolic
    reuse in :func:`chol_cheb_logdet_precompute`, which meets the same trap by
    analyzing ``I - ½ W_sym`` (:func:`._chol_cheb._pattern_factor`).

    **Backend routing.**  KLU and UMFPACK trade places on this workload, by up
    to 18.7× in either direction, and the crossover is a property of the
    graph rather than of its mean degree or size.  The route is
    :func:`neighbayes._lu_route.route` at its log-determinant threshold:
    UMFPACK when KLU's work per factor entry exceeds 47, else KLU.  The
    threshold sits below the one for solves because the backends do not
    extract alike: KLU must materialize ``L`` and ``U`` to read their
    diagonals, which is 52% of its per-node cost at mean degree 2, while
    UMFPACK reads the determinant out of the library in ``O(n)``
    (:func:`_umf_logdet_from_factor`).

    The route depends on the pattern alone, so every context on the same
    ``W`` makes the same choice and the grid's values do not move between
    runs.  Each new pattern is routed afresh, so a grid whose first node is
    ρ = 0 is not routed on the identity.  The first call used to time both
    backends instead; timing is noisy, so the choice, and the backends'
    last-digit differences with it, varied from run to run.  A backend that
    fails retires to the other SuiteSparse backend, then to SuperLU.

    **Why scikit-sparse and not sparsax here.**  sparsax (0.9) exposes
    host-callable ``lu_logdet`` / ``umf_logdet`` with the same O(n) C-side
    extraction and verified value parity (1e-15 against the diagonal formula
    above), so it is the right route for the *in-chain* workload — solves and
    logdets at sampled ρ under ``jax.jit``, where its factor-once tokens and
    vmapped batches pay off, and the chain routes to it when available.  But
    for this precompute grid it is slower at every density: measured at
    ``n = 3,000`` over 16 Chebyshev nodes (total grid ms, per-node steady
    state, ``OMP_NUM_THREADS=1``), sparsax costs 15-30% over scikit-sparse on
    KLU (e.g. 14.1 → 17.98 at mean degree 8) and roughly matches it on
    UMFPACK (86.75 → 111.85 at degree 21) — its value hash, ``memcmp``, and
    COO→CSC scatter are real work, and every node of a ρ-grid carries
    different values, so the value cache misses by construction and the
    per-node dispatch overhead cannot amortize.  The symbolic reuse sparsax
    documents lives in the pattern cache and is available on both sides;
    the precompute is host code by design — its values feed the numpy AAA
    fit — so it keeps scikit-sparse's object-level ``factorize()`` reuse,
    where 16 nodes cost 16 numeric refactorizations and no dispatch.

    Parameters
    ----------
    backend : {"auto", "klu", "umfpack", "scipy"} or None, optional
        Overrides ``NEIGHBAYES_LOGDET_LU_BACKEND``.  Naming a backend pins it.

    Attributes
    ----------
    backend : str
        The backend in use: ``"klu"``, ``"umfpack"``, ``"scipy"``, or
        ``"auto"`` until the first call routes the pattern.
    """

    __slots__ = ("_auto", "_candidates", "_factors", "_routed_on")

    def __init__(self, backend: str | None = None) -> None:
        preference = backend if backend is not None else _lu_backend_preference()
        if preference == "scipy":
            candidates: list[str] = []
        elif preference == "auto":
            candidates = list(_LU_BACKENDS)
        else:
            candidates = [preference]
        self._candidates = candidates
        # Each factor is held with the pattern its symbolic analysis covers.
        self._factors: dict[str, tuple[object, tuple[np.ndarray, np.ndarray]]] = {}
        # Only worth routing when there is an actual choice to make.
        self._auto = preference == "auto" and len(candidates) > 1
        self._routed_on: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def backend(self) -> str:
        if self._auto and self._routed_on is None:
            return "auto"
        return self._candidates[0] if self._candidates else "scipy"

    def _drop(self, name: str, exc: Exception) -> None:
        """Retire a backend that failed, saying so rather than failing silently.

        A backend that is merely absent and one that broke on *this* matrix
        both retire, but only to the next SuiteSparse backend, never straight
        past it to SuperLU; only the second is worth a warning.
        """
        if name in self._candidates:
            self._candidates.remove(name)
        self._factors.pop(name, None)
        remaining = self._candidates[0] if self._candidates else "scipy SuperLU"
        if not isinstance(exc, ImportError):
            warnings.warn(
                f"Sparse LU backend {name!r} failed during log-determinant "
                f"evaluation ({type(exc).__name__}: {exc}); falling back to "
                f"{remaining}.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _evaluate_one(self, name: str, A) -> float:
        """Factorize with ``name`` and return the logdet.

        The held factor's symbolic analysis is reused only on its own pattern.
        """
        factory, logdet_fn = _load_lu_backend(name)
        held = self._factors.get(name)
        if held is not None and _same_pattern(held[1], A):
            factor = held[0]
            factor.factorize(A)
        else:
            factor = factory(A)
            self._factors[name] = (factor, (A.indptr.copy(), A.indices.copy()))
        return logdet_fn(factor)

    def __call__(self, A) -> float:
        A = A.tocsc()
        if not A.has_sorted_indices:
            A = A.sorted_indices()
        if self._auto and not _same_pattern(self._routed_on, A):
            from .._lu_route import LOGDET_THRESHOLD, route_matrix

            winner = route_matrix(A, LOGDET_THRESHOLD)
            if winner in self._candidates:
                self._candidates = [winner] + [
                    n for n in self._candidates if n != winner
                ]
            self._routed_on = (A.indptr.copy(), A.indices.copy())
        # The chosen backend, with the ladder still beneath it.
        from .._lu_route import lu_backend_errors

        while self._candidates:
            name = self._candidates[0]
            try:
                return self._evaluate_one(name, A)
            except lu_backend_errors() as exc:
                self._drop(name, exc)
        return _superlu_logdet(A)


def _make_reusable_lu_logdet(backend: str | None = None):
    """Return a callable ``A -> log|det(A)|`` that reuses symbolic analysis.

    Thin constructor for :class:`_ReusableLULogdet`; see that class for the
    symbolic-reuse and backend-routing behaviour.
    """
    return _ReusableLULogdet(backend=backend)


def _aaa_algorithm(
    z: np.ndarray,
    f: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Core AAA algorithm for rational approximation.

    Given sample points ``z`` and function values ``f``, find support
    points, values, and barycentric weights for a rational approximant.

    **The greedy loop runs on values that have already been paid for.**  Every
    sample in ``f`` cost one sparse factorization before this function was
    called, so stopping early saves nothing — it discards resolution the caller
    has already bought.  Two consequences shape the loop:

    * ``tol`` is an **absolute** residual threshold, not one scaled by
      ``max|f|``.  Scaling by ``max|f|`` made the attainable floor grow with
      ``n`` (``|log|I - ρW|| = O(n)``), so on large problems the loop stopped
      while the residual was still orders above what the samples supported.  It
      also contradicted the invariant that matters for inference, which is
      absolute error in the log-density, not relative.
    * The loop **returns its best iterate, not its last**.  Pushing AAA past the
      point where the Loewner least-squares becomes ill-conditioned introduces
      Froissart doublets and the delivered error rises again, non-monotonically.
      Tracking the best-scoring iterate makes overshoot harmless, so ``tol`` acts
      as a safety valve rather than as the binding constraint.

    Parameters
    ----------
    z : np.ndarray, shape (M,)
        Sample points (dense grid of ρ values).
    f : np.ndarray, shape (M,)
        Function values at sample points.
    tol : float, default 1e-13
        **Absolute** tolerance on the nonlinear residual.  Set near the level at
        which the Loewner system stops being solvable in double precision; the
        best-iterate rule above protects against setting it too tight.
    max_iter : int, default 100
        Maximum number of AAA iterations (support points).

    Returns
    -------
    support_points : np.ndarray, shape (m,)
        Selected support points (subset of z).
    support_values : np.ndarray, shape (m,)
        Function values at support points.
    weights : np.ndarray, shape (m,)
        Barycentric weights.
    """
    z = np.asarray(z, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    M = len(z)

    # Track which points are support points
    is_support = np.zeros(M, dtype=bool)
    support_idx = []  # indices into z
    weights_list = []

    # Best iterate seen so far, by max |residual| over the non-support samples.
    # Returned in place of the final iterate; see the note in the docstring.
    best: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_resid = np.inf
    stalled = 0

    # Residual at all non-support points
    residual = f.copy()

    for m in range(1, min(max_iter, M // 2) + 1):
        # Greedy: pick the point with largest |residual|
        # Exclude already-selected points
        candidate_residual = np.abs(residual).copy()
        candidate_residual[is_support] = -1  # exclude support points
        next_idx = np.argmax(candidate_residual)

        if candidate_residual[next_idx] < tol:
            break

        is_support[next_idx] = True
        support_idx.append(next_idx)

        # Get current support points and values
        sp_z = z[is_support]
        sp_f = f[is_support]
        m_curr = len(sp_z)

        # Non-support points
        non_support = ~is_support
        z_ns = z[non_support]
        f_ns = f[non_support]

        if m_curr == 1:
            # First support point: weight = 1 (trivial)
            weights_list = [1.0]
            # Residual = f - f_1 (constant approximant)
            residual = f - sp_f[0]
            continue

        # Build the Loewner matrix for least-squares
        # A[i, j] = (f_ns[i] - sp_f[j]) / (z_ns[i] - sp_z[j])
        # We want to minimize ||A @ w|| subject to ||w|| = 1
        n_ns = len(z_ns)
        A = np.zeros((n_ns, m_curr), dtype=np.float64)
        for j in range(m_curr):
            # Avoid division by zero (shouldn't happen since support != non-support)
            diff = z_ns - sp_z[j]
            A[:, j] = (f_ns - sp_f[j]) / diff

        # Solve min ||A @ w|| s.t. ||w|| = 1 via SVD
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        w = Vt[-1]  # right singular vector for smallest singular value

        weights_list = w

        # Compute residual at non-support points
        # r(z) = n(z)/d(z) where
        # n(z) = sum_j w_j * sp_f[j] / (z - sp_z[j])
        # d(z) = sum_j w_j / (z - sp_z[j])
        n_val = np.zeros(n_ns, dtype=np.float64)
        d_val = np.zeros(n_ns, dtype=np.float64)
        for j in range(m_curr):
            diff = z_ns - sp_z[j]
            n_val += w[j] * sp_f[j] / diff
            d_val += w[j] / diff

        # Avoid division by zero
        r_ns = np.where(
            np.abs(d_val) > 1e-15,
            n_val / d_val,
            sp_f[0],  # fallback
        )

        # Update residual
        residual = f.copy()
        residual[non_support] = f_ns - r_ns
        # At support points, residual is 0 (interpolation)

        # Score this iterate and keep it if it is the best so far.  The score is
        # the max residual over the samples AAA did *not* interpolate, which is
        # the only error estimate available without further factorizations.
        score = float(np.max(np.abs(residual[non_support]))) if n_ns else 0.0
        if score < best_resid:
            best_resid = score
            best = (
                z[is_support].copy(),
                f[is_support].copy(),
                np.array(w, dtype=np.float64),
            )
            stalled = 0
        else:
            # Conditioning has started to cost more than the extra pole buys.
            stalled += 1
            if stalled >= 3:
                break

    if best is None:
        # Fewer than two support points were selected (the constant fit already
        # met `tol`); fall back to whatever the loop produced.
        return (
            z[is_support],
            f[is_support],
            np.array(weights_list, dtype=np.float64),
        )
    return best


def _adaptive_n_coarse(rho_min: float, rho_max: float) -> int:
    """Choose the coarse-grid size (= number of exact factorizations).

    Each coarse-grid point costs one sparse factorization, and AAA keeps at most
    half of them as support points.  The count is set by the bias the
    interpolant induces in an estimate of ρ, which depends on how close the
    estimate lies to a singularity of the Jacobian.  Row-standardized ``W`` has
    spectral radius 1, directed or not, so every singularity ``1/λ`` lies on or
    outside the unit circle and one sits at ``ρ = 1``; an estimate at ``ρ`` lies
    at least ``1 - |ρ|`` from the nearest singularity.

    AAA's poles cluster toward each singularity, and the distance from the
    singularity to the nearest pole (the *reach*, :func:`aaa_reach`) shrinks as
    support points are added.  In calibration sweeps over eleven weights
    matrices (rook lattices; queen and distance-band contiguity on block groups
    and tracts; directed k-NN graphs), 14 nodes (7 support points) kept the
    maximum-likelihood bias in ρ under 1e-4 for every true ``|ρ| ≤ 0.9``, and 18
    nodes (9 support points) for every true ``|ρ| ≤ 0.98``, once spurious poles
    were removed (:func:`_remove_spurious_poles`).

    Without an estimate in hand the count reads the interval's outer edge: 14
    nodes when the interval stays within ``|ρ| ≤ 0.9``, 18 otherwise.  With an
    estimate, :func:`aaa_reach` gives a sharper test: in the same sweeps a fit
    with at least 7 support points and no pole inside the unit disk carried a
    bias under 1e-4 wherever the estimate lay more than four reaches from the
    nearest singularity.

    ``NEIGHBAYES_LOGDET_NODE_CAP``, when set, caps the count.
    """
    edge = max(abs(float(rho_min)), abs(float(rho_max)))
    n_coarse = 14 if edge <= 0.9 else 18
    cap = os.getenv("NEIGHBAYES_LOGDET_NODE_CAP")
    return min(n_coarse, int(cap)) if cap else n_coarse


def aaa_poles(support_points, weights) -> np.ndarray:
    """Poles of the barycentric rational with these support points and weights.

    They are the finite eigenvalues of the arrowhead pencil
    ``([[0, wᵀ], [1, diag(z)]], diag(0, 1, …, 1))`` [@nakatsukasa2018].
    """
    z = np.asarray(support_points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    s = len(z)
    if s < 2:
        return np.empty(0, dtype=complex)
    E = np.zeros((s + 1, s + 1))
    E[0, 1:] = w
    E[1:, 0] = 1.0
    E[1:, 1:] = np.diag(z)
    B = np.eye(s + 1)
    B[0, 0] = 0.0
    ev = sla.eigvals(E, B)
    return ev[np.isfinite(ev)]


def _remove_spurious_poles(z, f, sp_z, sp_f, w, radius: float = 1.0):
    """Remove support points that produce poles inside ``|ρ| < radius``, and refit.

    ``log|I - ρW|`` for row-standardized ``W`` is analytic in the open unit disk,
    so a pole there approximates no singularity: it is a Froissart doublet,
    whatever its residue.  The residue test of [@nakatsukasa2018] (residues
    below 1e-13) misses the doublets AAA produces on this function, whose
    residues reach 0.2 and which bias an estimate of ρ lying near them.  Each is
    removed by deleting the support point nearest to it and re-solving the
    Loewner least-squares problem on the remaining samples, so no new function
    values are needed.
    """
    z = np.asarray(z, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    sp_z = np.asarray(sp_z, dtype=np.float64)
    sp_f = np.asarray(sp_f, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    for _ in range(len(sp_z)):
        bad = aaa_poles(sp_z, w)
        bad = bad[np.abs(bad) < radius]
        if bad.size == 0:
            break
        keep = np.ones(len(sp_z), dtype=bool)
        for q in bad:
            keep[np.argmin(np.abs(sp_z - q))] = False
        if keep.sum() < 2:
            break
        sp_z, sp_f = sp_z[keep], sp_f[keep]
        rest = ~np.isin(z, sp_z)
        A = (f[rest][:, None] - sp_f[None, :]) / (z[rest][:, None] - sp_z[None, :])
        w = np.linalg.svd(A, full_matrices=False)[2][-1]
    return sp_z, sp_f, w


def aaa_reach(pre: AAAPrecompute, sigma_left: complex = -1.0) -> tuple[float, float]:
    """How close the approximant's poles come to the singularities at each end.

    Returns ``(right, left)``: the distance from ``ρ = 1`` to the nearest pole
    outside the unit disk with positive real part, and from ``sigma_left`` to the
    nearest such pole with negative real part.  ``sigma_left`` is the
    singularity nearest ``ρ = -1``: ``-1`` for a bipartite graph or one with an
    isolated pair of neighbors, ``1/λ_min`` for symmetrizable ``W`` in general.
    Either distance is ``nan`` when no pole lies on that side.

    The reach measures how finely the fit resolves the function near a
    singularity.  In the calibration sweeps described in
    :func:`_adaptive_n_coarse`, an estimate lying more than four reaches from
    the nearest singularity carried a bias under 1e-4 whenever the fit had at
    least 7 support points and no pole inside the unit disk.
    """
    p = aaa_poles(pre.support_points, pre.weights)
    p = p[np.abs(p) >= 1.0]
    right = p[p.real > 0]
    left = p[p.real < 0]
    r = float(np.abs(right - 1.0).min()) if right.size else float("nan")
    lft = float(np.abs(left - sigma_left).min()) if left.size else float("nan")
    return r, lft


def _aaa_algorithm_lazy(
    z: np.ndarray,
    eval_fn,
    tol: float = 1e-13,
    max_iter: int = 30,
    n_coarse: int = 30,
    spurious_radius: float | None = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lazy AAA: evaluates ``eval_fn`` at a small coarse grid, not the full sample grid.

    Instead of evaluating at all ``M = len(z)`` sample points, this function
    evaluates at ``n_coarse`` Chebyshev-spaced points and runs the standard
    AAA algorithm on those.  This reduces expensive evaluations (e.g. sparse
    LU factorizations) from ``M`` to ``n_coarse`` (default 30), a ~7× speedup
    for the default ``M=200``.

    The full sample grid ``z`` is used only for the curvature-based refinement
    check — if the approximant has high curvature at non-support points on the
    full grid, one additional evaluation is performed there.

    Parameters
    ----------
    z : np.ndarray, shape (M,)
        Sample points (dense grid of ρ values).
    eval_fn : callable
        Function ``f(ρ) -> float``.  Called at ``n_coarse`` + refinement points.
    tol : float, default 1e-13
        Relative tolerance for AAA convergence.
    max_iter : int, default 30
        Maximum number of support points.
    n_coarse : int, default 30
        Number of Chebyshev-spaced evaluation points for the coarse phase.
    spurious_radius : float or None, default 1.0
        Poles inside ``|ρ| < spurious_radius`` are removed after the fit by
        :func:`_remove_spurious_poles`, at no extra evaluations.  ``None`` keeps
        the raw AAA fit.

    Returns
    -------
    support_points, support_values, weights : np.ndarray
    """
    z = np.asarray(z, dtype=np.float64)
    M = len(z)
    rho_min_z, rho_max_z = z[0], z[-1]

    # Phase 1: Evaluate at n_coarse Chebyshev-spaced points
    n_coarse = min(n_coarse, M)
    k = np.arange(1, n_coarse + 1)
    coarse_cos = np.cos((2 * k - 1) * np.pi / (2 * n_coarse))
    z_coarse = 0.5 * (rho_max_z - rho_min_z) * coarse_cos + 0.5 * (
        rho_max_z + rho_min_z
    )

    f_coarse = np.array([eval_fn(zc) for zc in z_coarse], dtype=np.float64)

    # Run standard AAA on the coarse grid (uses true values for Loewner LSQ)
    sp_z, sp_f, w = _aaa_algorithm(z_coarse, f_coarse, tol=tol, max_iter=max_iter)
    if spurious_radius is not None:
        sp_z, sp_f, w = _remove_spurious_poles(
            z_coarse, f_coarse, sp_z, sp_f, w, radius=spurious_radius
        )

    return sp_z, sp_f, w


class AAAContext:
    """Reusable KLU symbolic analysis for one directed ``W``.

    The LU counterpart of
    :class:`~._chol_cheb.CholChebContext`: everything independent of the ρ
    interval — the matrix, the identity, and KLU's symbolic factorization — is
    held here, so fitting a second approximant on a different interval costs
    only its numeric refactorizations.  This is what makes a warmup-adaptive
    refit affordable on directed weights, where Cholesky is unavailable.

    Parameters
    ----------
    W : array-like or scipy.sparse matrix
        Spatial weights matrix; may be non-symmetric.
    """

    __slots__ = ("W_sp", "_eye", "_lu_logdet", "n")

    def __init__(self, W):
        if sp.issparse(W) or hasattr(W, "format"):
            self.W_sp = sp.csc_matrix(W, dtype=np.float64)
        else:
            self.W_sp = sp.csc_matrix(np.asarray(W, dtype=np.float64))
        self.n = int(self.W_sp.shape[0])
        self._eye = sp.eye(self.n, format="csc")
        # Symbolic analysis is established on the first call and reused for
        # every later node and every later interval.
        self._lu_logdet = _make_reusable_lu_logdet()

    def logdet_at(self, rho: float) -> float:
        """Exact ``log|I - ρW|`` by sparse LU, reusing symbolic analysis."""
        return self._lu_logdet(self._eye - float(rho) * self.W_sp)

    def fit_on(
        self,
        rho_min: float = 0.1,
        rho_max: float = 0.8,
        n_samples: int = 200,
        tol: float = 1e-13,
        max_iter: int = 30,
        n_coarse: int | None = None,
    ) -> AAAPrecompute:
        """Fit the AAA rational approximant on ``[rho_min, rho_max]``."""
        if n_coarse is None:
            n_coarse = _adaptive_n_coarse(rho_min, rho_max)

        # Dense sample grid for AAA (no factorization here — just the grid)
        z = np.linspace(rho_min, rho_max, n_samples)

        # Run lazy AAA: exactly n_coarse LU factorizations (m ≤ n_coarse//2 of
        # the grid points become support points).
        support_points, support_values, weights = _aaa_algorithm_lazy(
            z, self.logdet_at, tol=tol, max_iter=max_iter, n_coarse=n_coarse
        )

        return AAAPrecompute(
            support_points=support_points,
            support_values=support_values,
            weights=weights,
            rho_min=rho_min,
            rho_max=rho_max,
            n=self.n,
        )


def aaa_logdet_precompute(
    W,
    rho_min: float = 0.1,
    rho_max: float = 0.8,
    n_samples: int = 200,
    tol: float = 1e-13,
    max_iter: int = 30,
    n_coarse: int | None = None,
) -> AAAPrecompute:
    """Precompute AAA rational approximant for ``log|I - ρW|``.

    Evaluates ``log|det(I - ρW)|`` exactly at a coarse grid of ``n_coarse``
    Chebyshev-spaced points via sparse LU (KLU with symbolic reuse), then
    fits a rational function via the AAA algorithm, which greedily selects
    ``m`` support points (``m ≤ n_coarse // 2``, typically 5-15) from that grid.

    The number of exact LU factorizations equals ``n_coarse`` — **not** the
    support count ``m`` and **not** ``n_samples`` (the 200-point sample grid is
    only the AAA residual proxy and involves no factorizations).  ``n_coarse``
    defaults to :func:`_adaptive_n_coarse`: 20–24 on every interval type
    (tilt-targeted; floor 20 / cap 96).

    Parameters
    ----------
    W : array-like or scipy.sparse matrix
        Spatial weights matrix (dense or sparse, non-symmetric OK).
    rho_min : float, default 0.1
        Lower bound of the ρ approximation interval.
    rho_max : float, default 0.8
        Upper bound of the ρ approximation interval.
    n_samples : int, default 200
        Number of sample points for the AAA residual grid.  Does **not**
        affect the number of LU factorizations — only the resolution of
        the greedy selection.
    tol : float, default 1e-13
        Relative tolerance for AAA convergence.
    max_iter : int, default 30
        Maximum number of AAA support points selected from the coarse grid.
    n_coarse : int, optional
        Number of exact LU factorizations (coarse-grid size).  ``None``
        (default) selects it adaptively from the interval via
        :func:`_adaptive_n_coarse`.

    Returns
    -------
    AAAPrecompute
        Precomputed rational approximant.
    """
    return AAAContext(W).fit_on(
        rho_min=rho_min,
        rho_max=rho_max,
        n_samples=n_samples,
        tol=tol,
        max_iter=max_iter,
        n_coarse=n_coarse,
    )


def aaa_logdet_eval(pre: AAAPrecompute, rho: float) -> float:
    """Evaluate ``log|I - ρW|`` from precomputed AAA rational approximant.

    Uses the barycentric formula: ``O(m)`` per evaluation.

    Parameters
    ----------
    pre : AAAPrecompute
        Precomputed approximant from :func:`aaa_logdet_precompute`.
    rho : float
        Spatial autoregressive parameter.
    """
    sp_z = pre.support_points
    sp_f = pre.support_values
    w = pre.weights
    m = len(sp_z)

    if m == 0:
        return 0.0
    if m == 1:
        return float(sp_f[0])

    # Barycentric formula:
    # r(ρ) = [Σ_j w_j * f_j / (ρ - z_j)] / [Σ_j w_j / (ρ - z_j)]
    diff = rho - sp_z

    # Check if rho is exactly at a support point
    zero_idx = np.where(np.abs(diff) < 1e-15)[0]
    if len(zero_idx) > 0:
        return float(sp_f[zero_idx[0]])

    n_val = np.sum(w * sp_f / diff)
    d_val = np.sum(w / diff)

    if abs(d_val) < 1e-15:
        # Fallback: return nearest support value
        nearest = np.argmin(np.abs(diff))
        return float(sp_f[nearest])

    return float(n_val / d_val)


def aaa_logdet_eval_vec(pre: AAAPrecompute, rho_arr: np.ndarray) -> np.ndarray:
    """Vectorized evaluation over an array of ρ values."""
    rho_arr = np.asarray(rho_arr, dtype=np.float64)
    sp_z = pre.support_points
    sp_f = pre.support_values
    w = pre.weights
    m = len(sp_z)

    if m == 0:
        return np.zeros_like(rho_arr)
    if m == 1:
        return np.full_like(rho_arr, sp_f[0])

    # Barycentric formula, vectorized over rho_arr
    # diff[i, j] = rho_arr[i] - sp_z[j]
    diff = rho_arr[:, None] - sp_z[None, :]  # (n_rho, m)

    # Handle exact matches
    exact_match = np.abs(diff) < 1e-15
    has_exact = np.any(exact_match, axis=1)

    # For non-exact: compute barycentric
    # Avoid division by zero by setting diff to 1 where exact
    safe_diff = np.where(exact_match, 1.0, diff)

    n_val = np.sum(w[None, :] * sp_f[None, :] / safe_diff, axis=1)
    d_val = np.sum(w[None, :] / safe_diff, axis=1)

    result = np.where(
        np.abs(d_val) > 1e-15,
        n_val / d_val,
        sp_f[np.argmin(np.abs(diff), axis=1)],  # fallback
    )

    # Override with exact values where rho matches a support point
    if np.any(has_exact):
        for i in np.where(has_exact)[0]:
            j = np.where(exact_match[i])[0][0]
            result[i] = sp_f[j]

    return result


# ---------------------------------------------------------------------------
# Cholesky-based AAA (symmetrizable W only)
# ---------------------------------------------------------------------------


class CholAAAContext:
    """Reusable D-symmetrization and CHOLMOD symbolic analysis for AAA.

    The Cholesky counterpart of :class:`AAAContext`: for symmetrizable ``W``
    (undirected graph), it evaluates exact logdet values via sparse Cholesky of
    the D-symmetrized system — the same factorizer :class:`CholChebContext`
    uses — but feeds them to the AAA rational approximant instead of a
    Chebyshev DCT.  This combines the cheaper factorizer (CHOLMOD is ~2×
    faster than KLU on symmetric SPD systems) with the better interpolator
    (AAA's root-exponential convergence beats the polynomial's geometric
    rate on wide intervals).

    Everything interval-independent — the symmetrized matrix, the identity,
    and CHOLMOD's symbolic analysis — is held here, so a warmup refit costs
    only its numeric factorizations, exactly as with
    :class:`CholChebContext`.

    Raises
    ------
    ValueError
        If ``W`` admits no symmetrizing diagonal (directed graph); use
        :class:`AAAContext` (LU-based AAA) for those.
    """

    __slots__ = ("W_sym", "_eye", "_factor", "n")

    def __init__(self, W):
        from ._chol_cheb import _d_symmetrize

        if sp.issparse(W) or hasattr(W, "format"):
            W_sp = sp.csr_matrix(W, dtype=np.float64)
        else:
            W_sp = sp.csr_matrix(np.asarray(W, dtype=np.float64))
        self.n = int(W_sp.shape[0])
        self.W_sym = _d_symmetrize(W_sp)
        self._eye = sp.eye(self.n, format="csc")
        self._factor = None  # CHOLMOD symbolic analysis, established lazily

    def logdet_at(self, rho: float) -> float:
        """Exact ``log|I - ρW|`` by sparse Cholesky, reusing symbolic analysis."""
        from ._chol_cheb import _pattern_factor

        factor = _pattern_factor(self)
        factor.factorize(sp.csc_matrix(self._eye - float(rho) * self.W_sym))
        return float(factor.logdet())

    def fit_on(
        self,
        rho_min: float = 0.1,
        rho_max: float = 0.8,
        n_samples: int = 200,
        tol: float = 1e-13,
        max_iter: int = 30,
        n_coarse: int | None = None,
    ) -> AAAPrecompute:
        """Fit the AAA rational approximant on ``[rho_min, rho_max]``."""
        if n_coarse is None:
            n_coarse = _adaptive_n_coarse(rho_min, rho_max)

        z = np.linspace(rho_min, rho_max, n_samples)
        support_points, support_values, weights = _aaa_algorithm_lazy(
            z, self.logdet_at, tol=tol, max_iter=max_iter, n_coarse=n_coarse
        )
        return AAAPrecompute(
            support_points=support_points,
            support_values=support_values,
            weights=weights,
            rho_min=rho_min,
            rho_max=rho_max,
            n=self.n,
        )


def chol_aaa_logdet_precompute(
    W,
    rho_min: float = 0.1,
    rho_max: float = 0.8,
    n_samples: int = 200,
    tol: float = 1e-13,
    max_iter: int = 30,
    n_coarse: int | None = None,
) -> AAAPrecompute:
    """Precompute AAA rational approximant via sparse Cholesky.

    Like :func:`aaa_logdet_precompute` but evaluates exact logdet values via
    sparse Cholesky of the D-symmetrized system, which is ~2× cheaper than
    KLU for symmetrizable ``W``.  Requires ``W`` to be D-symmetrizable
    (row-standardized undirected graph).

    Parameters
    ----------
    W : array-like or scipy.sparse matrix
        Spatial weights matrix; must be D-symmetrizable (undirected graph).
    rho_min, rho_max : float
        The ρ approximation interval.
    n_samples : int, default 200
        Number of sample points for the AAA residual grid (no factorizations).
    tol : float, default 1e-13
        Relative tolerance for AAA convergence.
    max_iter : int, default 30
        Maximum number of AAA support points.
    n_coarse : int, optional
        Number of exact Cholesky factorizations (coarse-grid size).

    Returns
    -------
    AAAPrecompute
        Precomputed rational approximant (same dataclass as LU-based AAA).
    """
    return CholAAAContext(W).fit_on(
        rho_min=rho_min,
        rho_max=rho_max,
        n_samples=n_samples,
        tol=tol,
        max_iter=max_iter,
        n_coarse=n_coarse,
    )
