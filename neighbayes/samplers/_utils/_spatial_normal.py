"""Sparse factorization of spatial precision matrices, and the solves around it.

:class:`CholmodFactor` factors an SPD precision with CHOLMOD through
``scikit-sparse``, and draws from :math:`N(m,
P^{-1})` by undoing its fill-reducing permutation:

.. math::
    P_{perm} P P_{perm}^\top = LL^\top, \\qquad
    x = m + P_{perm}^\top L^{-\top} z, \\quad z \\sim N(0, I).

:func:`cg_solve` is the preconditioned conjugate-gradient solve the flow
samplers use, and :func:`_series_radius` the safe radius of a Krylov series in
:math:`\\Delta\rho`.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sksparse.cholmod import CholeskyFactor as _SkCholeskyFactor
from sksparse.cholmod import CholmodNotPositiveDefiniteError

# ---------------------------------------------------------------------------
# CHOLMOD factorization wrapper
# ---------------------------------------------------------------------------


class NotPositiveDefiniteError(np.linalg.LinAlgError):
    """A matrix handed to :class:`CholmodFactor` is not positive definite."""


#: What a sparse factorization of ``I − ρW`` (or of a precision built from
#: it) raises when the matrix is singular or indefinite, as at the edge of a
#: parameter's support: :class:`NotPositiveDefiniteError` and numpy's errors
#: are ``LinAlgError``; SuperLU raises ``RuntimeError``.
FACTORIZATION_ERRORS = (np.linalg.LinAlgError, RuntimeError)


class CholmodFactor:
    """A CHOLMOD factorization for a fixed sparsity pattern.

    Holds the symbolic analysis, so ``factorize`` does only the numeric
    factorization when the values change and the pattern does not, as with the
    ρ block of a Gibbs sampler.

    scikit-sparse 0.5's ``factorize`` ends by converting to a simplicial factor,
    and refactoring a simplicial factor is itself simplicial, 5× slower than
    supernodal at n ≈ 160,000.  So the analysis is kept untouched and each
    ``factorize`` refactors a copy of it, which runs supernodally whenever the
    analysis chose that.

    Parameters
    ----------
    pattern_matrix : sparse matrix
        An SPD matrix with the target sparsity pattern, factored at once.
    """

    def __init__(self, pattern_matrix: sp.spmatrix) -> None:
        self._pattern_matrix = sp.csc_matrix(pattern_matrix, copy=True)
        self._setup()

    def _setup(self) -> None:
        self._n = self._pattern_matrix.shape[0]
        self._symbolic = _SkCholeskyFactor(self._pattern_matrix)
        self.factorize(self._pattern_matrix)

    def __getstate__(self) -> dict:
        """Support pickling: store pattern matrix, drop C factor."""
        return {"_pattern_matrix": self._pattern_matrix}

    def __setstate__(self, state: dict) -> None:
        """Reconstruct the factorization from the pattern matrix on unpickle."""
        self._pattern_matrix = state["_pattern_matrix"]
        self._setup()

    def factorize(self, matrix: sp.spmatrix) -> None:
        """Factor a new SPD matrix with the same sparsity pattern, or a part of it."""
        try:
            self._factor = self._symbolic.copy().factorize(sp.csc_matrix(matrix))
        except CholmodNotPositiveDefiniteError as exc:
            raise NotPositiveDefiniteError(str(exc)) from exc

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve P x = rhs."""
        return self._factor.solve(rhs)

    def logdet(self) -> float:
        """Return log|P|."""
        return self._factor.logdet()

    @property
    def perm(self) -> np.ndarray:
        """The fill-reducing permutation: ``P[perm][:, perm] = L Lᵀ``."""
        return self._factor.get_perm()

    def lower(self) -> sp.csc_matrix:
        """``L``, with sorted columns."""
        L = sp.csc_matrix(self._factor.L)
        L.sort_indices()
        return L

    def sample(
        self,
        mean_term: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw from N(m, P⁻¹) where m = P⁻¹ @ mean_term.

        CHOLMOD factors a *permuted* matrix, P_perm P P_permᵀ = L Lᵀ,
        where P_perm is a fill-reducing permutation.  A correct draw
        must undo that permutation:

            m = P⁻¹ @ mean_term            (CHOLMOD solve)
            w = L⁻ᵀ z,  z ~ N(0, I)        (solve in permuted order)
            x = m + P_permᵀ w              (undo permutation)

        which gives Cov(x - m) = P_permᵀ (L Lᵀ)⁻¹ P_perm = P⁻¹.

        Parameters
        ----------
        mean_term : ndarray of shape (n,)
            The precision-weighted mean: P @ m.
        rng : numpy.random.Generator
            Random state.

        Returns
        -------
        x : ndarray of shape (n,)
            Draw from N(m, P⁻¹).
        """
        m = self.solve(mean_term)
        z = rng.standard_normal(self._n)
        # w = L^{-T} z in the permuted ordering.
        w = self._factor.solve(z, system="Lt")
        # Undo the fill-reducing permutation: draw[perm] = w  ==  P_permᵀ w.
        draw = np.empty_like(w)
        draw[self.perm] = w
        return m + draw


# ---------------------------------------------------------------------------
# Preconditioned CG solve
# ---------------------------------------------------------------------------


def cg_solve(
    precision: sp.spmatrix | spla.LinearOperator,
    rhs: np.ndarray,
    *,
    tol: float = 1e-8,
    maxiter: int | None = None,
    preconditioner: str = "jacobi",
    diagonal: np.ndarray | None = None,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Solve P x = rhs for sparse SPD P via preconditioned CG.

    Parameters
    ----------
    precision : sparse matrix or LinearOperator of shape (n, n)
        Sparse SPD precision matrix, or a ``LinearOperator`` with
        a ``matvec`` method.  Passing a ``LinearOperator`` avoids
        constructing the full N×N sparse matrix when the matvec
        can be computed more efficiently (e.g., via Kronecker structure).
    rhs : ndarray of shape (n,)
        Right-hand side vector.
    tol : float, default 1e-8
        Convergence tolerance (relative residual norm).
    maxiter : int, optional
        Maximum iterations.  Defaults to 2 * n.
    preconditioner : {"jacobi", "none"}, default "jacobi"
        Preconditioner type.  "jacobi" uses M = diag(P), which
        is cheap and effective for diagonally-dominant spatial
        precision matrices.  For a ``LinearOperator``, which has no diagonal to
        read, pass it as ``diagonal``; without one the solve is unpreconditioned.
    diagonal : ndarray of shape (n,), optional
        ``diag(P)`` for the Jacobi preconditioner of a ``LinearOperator``.
    x0 : ndarray of shape (n,), optional
        Starting iterate (a warm start); zero by default.

    Returns
    -------
    x : ndarray of shape (n,)
        Approximate solution to P x = rhs.

    Notes
    -----
    For spatial precision matrices of the form
    P = I/σ² + diag(ω) - ρ(W+W^T)/σ² + ρ²W^TW/σ²,
    the Jacobi preconditioner M = diag(P) = I/σ² + diag(ω) is
    very effective because the diagonal dominates for typical
    spatial weights (small ρ and bounded ω).
    """
    n = precision.shape[0]
    if maxiter is None:
        maxiter = 2 * n

    # Accept both sparse matrices and LinearOperator
    if isinstance(precision, spla.LinearOperator):
        P_op = precision
        M_op = None
        if diagonal is not None and preconditioner == "jacobi":
            inv = 1.0 / np.asarray(diagonal, dtype=np.float64)
            M_op = spla.LinearOperator((n, n), matvec=lambda v: inv * v)
    else:
        P_csr = sp.csr_matrix(precision)
        P_op = P_csr

        # Build preconditioner LinearOperator (only for sparse matrices)
        if preconditioner == "jacobi":
            M_diag = P_csr.diagonal()
            M_diag = np.where(np.abs(M_diag) > 1e-15, M_diag, 1.0)
            M_inv_diag = 1.0 / M_diag
            M_op = spla.LinearOperator((n, n), matvec=lambda v: M_inv_diag * v)
        elif preconditioner == "none":
            M_op = None
        else:
            raise ValueError(f"Unknown preconditioner: {preconditioner!r}")

    # scipy >= 1.12 uses rtol/atol; older versions use tol.
    # Use rtol for forward compatibility.
    x, info = spla.cg(
        P_op,
        rhs,
        x0=x0,
        rtol=tol,
        maxiter=maxiter,
        M=M_op,
    )

    if info != 0:
        # CG did not converge — return best iterate anyway
        import warnings

        warnings.warn(
            f"CG did not converge after {maxiter} iterations "
            f"(info={info}). Returning best iterate.",
            RuntimeWarning,
            stacklevel=2,
        )

    return x


# ---------------------------------------------------------------------------
# Shift-invert Krylov basis for the precision matrix P(ρ)
# ---------------------------------------------------------------------------


# Safety factor applied to the estimated radius of convergence.
_SERIES_RADIUS_SAFETY = 0.6


def _series_radius(V_stack, safety: float = _SERIES_RADIUS_SAFETY) -> float:
    r"""Estimate the usable ``|Δρ|`` from the Taylor coefficients themselves.

    The series :math:`\sum_j \Delta\rho^j U_j` converges inside
    :math:`|\Delta\rho| < R` with :math:`R^{-1} = \limsup_j \|U_j\|^{1/j}`
    (Cauchy–Hadamard), so the coefficients already on the basis reveal the
    radius at no extra cost.

    The **root** test is used rather than the ratio ``‖U_j‖/‖U_{j+1}‖``: on
    real problems consecutive norms oscillate hard (ratios seen swinging
    between 0.1 and 1.9 within one basis), so any single ratio — the last
    pair especially — is meaningless.  Taking the minimum over ``j`` of
    :math:`(\|U_0\|/\|U_j\|)^{1/j}` is both stable and conservative.

    This matters because the precision series' radius depends on ``ω`` as
    well as ``ρ_c`` — ``P = diag(ω) + AᵀA/σ²`` approaches the singular
    ``AᵀA`` as ``ω → 0``, pulling the nearest singularity toward the real
    axis.  A fixed ``dmax`` cannot be safe across that range: at ``ω=0.02,
    ρ_c=0.95`` a radius of 0.4 gives a relative solve error of 2e+04, while
    the estimate below returns 0.097 and holds the error at 1e-03.
    """
    norms = np.array(
        [float(np.linalg.norm(V_stack[j])) for j in range(V_stack.shape[0])]
    )
    if norms.size < 2:
        return float("inf")
    n0 = max(norms[0], 1e-300)
    j = np.arange(1, norms.size)
    radii = (n0 / np.maximum(norms[1:], 1e-300)) ** (1.0 / j)
    return float(safety * np.min(radii))
