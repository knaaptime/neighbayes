"""Gaussian spatial Gibbs sampler for panel models with random effects.

Implements a partially collapsed Gibbs sampler (van Dyk & Park, 2008) for
RE panel models.  Each sweep draws

1. β | α, σ², ρ/λ, y        — conjugate normal
2. σ² | β, α, ρ/λ, y        — conjugate inverse-gamma
3. σ_α² | α                 — conjugate inverse-gamma
4. ρ/λ | β, σ², σ_α², y     — 1-D slice sampling with α integrated out
5. α | β, σ², σ_α², ρ/λ, y  — conjugate normal
6. σ_α | α̃, β, σ², ρ/λ, y  — the non-centered half (α̃ = α/σ_α held, α rescaled)

Step 4 marginalizes α, so step 5 must redraw α straight after it; the
stored state is then a draw from the joint posterior.  Integrating α out of
the ρ/λ update removes the α–ρ/λ correlation that would otherwise slow it.

Steps 3 and 6 interweave the centered and non-centered updates of σ_α (Yu &
Meng 2011).  The centered step alone mixes badly when each unit's periods say
little about its effect — small σ_α against σ/√T, the usual large-N, small-T
spatial panel (ESS ~1% of draws at N = 900, T = 3, σ_α = 0.3σ).  Given α̃ the
likelihood is Gaussian in σ_α, so step 6 is exact.

The key difference from the FE (within-transformed) Gibbs sampler is:
- FE models demean the data, eliminating α and σ_α²
- RE models keep the raw data and estimate α_i ~ N(0, σ_α²) explicitly

Conditional posteriors
----------------------
Given the model:
    y_it = ρ(Wy)_it + X_it β + α_i + ε_it    (SAR-RE)
    ε_it ~ N(0, σ²),  α_i ~ N(0, σ_α²)

Or for SEM-RE:
    y_it = X_it β + α_i + u_it
    u_it = λ(Wu)_it + ε_it
    ε_it ~ N(0, σ²),  α_i ~ N(0, σ_α²)

With D the ``n × N`` unit-indicator matrix, c_i the number of periods for
unit i, and A = I - ρW (or I - λW):

SAR-RE ρ step: r = y - Xβ - ρWy ~ N(Dα, σ²I), and DᵀD = diag(c) is
diagonal, so integrating α out by Woodbury gives

    log p(ρ | β, σ², σ_α², y) = log|A| - rᵀr/(2σ²)
                                + Σ_i τ_i (Dᵀr)_i² / (2σ⁴),
    τ_i = 1 / (c_i/σ² + 1/σ_α²),

a quadratic in ρ whose coefficients cost O(n) once per sweep.

SEM-RE λ step: with r = y - Xβ, B = AD and the sparse N × N precision
P(λ) = BᵀB/σ² + I/σ_α²,

    log p(λ | β, σ², σ_α², y) = log|A| - ½ log|P(λ)|
                                - rᵀAᵀAr/(2σ²) + qᵀP(λ)⁻¹q/(2σ⁴),
    q = DᵀAᵀAr.

BᵀB = diag(c) - λ(M1 + M1ᵀ) + λ²M2 with M1 = DᵀWD and M2 = DᵀWᵀWD
precomputed and sparse; each evaluation is one CHOLMOD numeric
refactorization on a fixed pattern.  The α draw uses the same P(λ).

Identification warning
----------------------
For SEM-RE models, the spatial error parameter λ is weakly identified
when random effects α are present.  The random effects absorb spatial
correlation across units, making it difficult for the data to distinguish
between λ (spatial error dependence) and σ_α² (between-unit variance).
Both Gibbs and NUTS samplers will tend to estimate λ near zero even when
the true λ is moderate, because the posterior genuinely concentrates
there.  This is a model identification issue, not a sampler bug.

For SAR-RE models, ρ is better identified because the spatial lag
enters the model directly (Wy), providing more information to separate
ρ from α.

Possible remedies for SEM-RE identification:
- Use fixed effects (within transform) instead of random effects
- Use the spatial Durbin error specification (SDEM), which adds WX terms
- Use longer panels (T → ∞) which provide more information

References
----------
van Dyk, D. A., & Park, T. (2008). Partially collapsed Gibbs samplers.
*Journal of the American Statistical Association*, 103(482), 790–796.

Baltagi, B. H. (2021). *Econometric Analysis of Panel Data* (6th ed.).
Springer.

LeSage, J. P., & Pace, R. K. (2009). *Introduction to Spatial
Econometrics*. CRC Press.

"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from ..._logdet import Logdet
from ...models.priors import REGibbsPriors
from .._utils._beta_prior import priors_precision
from .._utils._slice import (
    SliceWidthState,
    slice_sample_1d_adaptive,
    start_inside,
)
from .._utils._spatial_normal import CholmodFactor, NotPositiveDefiniteError

# ---------------------------------------------------------------------------
# State and configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class REGibbsState:
    """Mutable state for the RE panel Gibbs sampler.

    Parameters
    ----------
    beta : ndarray of shape (k,)
        Regression coefficients.
    sigma2 : float
        Residual variance σ².
    alpha : ndarray of shape (N,)
        Unit random effects.
    sigma_alpha2 : float
        Variance of random effects σ_α².
    rho : float
        Spatial autoregressive parameter (ρ for SAR, λ for SEM).
    """

    beta: np.ndarray
    sigma2: float
    alpha: np.ndarray
    sigma_alpha2: float
    rho: float


@dataclass
class REGibbsCache:
    """Precomputed data that doesn't change across Gibbs sweeps for RE models.

    Extends GaussianGibbsCache with RE-specific precomputed data.

    Parameters
    ----------
    XtX : ndarray of shape (k, k)
        X^T X matrix.
    XtX_cho : tuple of (ndarray, bool)
        Cholesky factor of X^T X from ``scipy.linalg.cho_factor``.
        Used for solving linear systems and quadratic forms involving
        (X^T X)^{-1} without forming the explicit inverse.
    logdet : Logdet
        The Jacobian's ``log|I - ρW|``.
    rho_lower : float
        Lower bound for ρ/λ.
    rho_upper : float
        Upper bound for ρ/λ.
    model_type : str
        One of "sar", "sem".
    Wy : ndarray of shape (n,) or None
        W @ y (precomputed for SAR).
    W_sparse : csr_matrix or None
        Sparse W matrix (for SEM residual filtering).
    N : int
        Number of cross-sectional units.
    T : int
        Number of time periods.
    unit_idx : ndarray of shape (n,)
        Maps observation index to unit index (obs i → unit i % N).
    """

    XtX: np.ndarray
    XtX_cho: tuple  # Cholesky factor from cho_factor(XtX)
    logdet: Logdet
    rho_lower: float
    rho_upper: float
    model_type: str = "sar"
    Wy: np.ndarray | None = None
    W_sparse: sp.csr_matrix | None = None
    N: int = 1
    T: int = 1
    unit_idx: np.ndarray | None = None
    # Periods per unit, c_i (DᵀD = diag(c)).
    unit_counts: np.ndarray | None = None
    # SEM-RE only: sparse λ-independent pieces of the α precision.
    sem_alpha: "SemReAlphaStructure | None" = None


# ---------------------------------------------------------------------------
# Block samplers
# ---------------------------------------------------------------------------


def _sample_beta_conjugate(
    r: np.ndarray,
    X: np.ndarray,
    XtX: np.ndarray,
    sigma2: float,
    priors: REGibbsPriors,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample β from conjugate normal posterior.

    Model: r = X β + ε,  ε ~ N(0, σ² I)
    Prior: β ~ N(μ₀, Λ₀)

    Posterior: β | · ~ N(β̂, Σ_β)
    where Σ_β = (X^T X / σ² + Λ₀⁻¹)⁻¹
          β̂ = Σ_β (X^T r / σ² + Λ₀⁻¹ μ₀)
    """
    k = X.shape[1]
    _, P0, P0_mu = priors_precision(priors, k)

    post_prec = XtX / sigma2 + P0
    Xtr = X.T @ r
    rhs = Xtr / sigma2 + P0_mu

    # Cholesky factorization: post_prec = L Lᵀ (SPD, lower-triangular L)
    # β = post_mean + L⁻ᵀ z has covariance L⁻ᵀ L⁻¹ = post_prec⁻¹.  Request
    # lower=True: scipy's default returns the upper factor U, and
    # solve_triangular(U, z, trans='T') then gives U⁻ᵀ z, whose covariance
    # U⁻ᵀ U⁻¹ is not post_prec⁻¹ — a silent bug.
    L, lower = cho_factor(post_prec, lower=True)
    post_mean = cho_solve((L, lower), rhs)
    z = rng.standard_normal(k)
    beta = post_mean + solve_triangular(L, z, lower=lower, trans="T")
    return beta


def _residual(
    state: REGibbsState, cache: REGibbsCache, y: np.ndarray, X: np.ndarray
) -> np.ndarray:
    """``ε``: ``y − ρWy − Xβ − Dα`` for SAR-RE, ``(I − λW)(y − Xβ − Dα)`` for SEM-RE."""
    alpha = state.alpha[cache.unit_idx]
    if cache.model_type == "sar":
        return y - state.rho * cache.Wy - X @ state.beta - alpha
    u = y - X @ state.beta - alpha
    return u - state.rho * (cache.W_sparse @ u)


@dataclass
class SemReAlphaStructure:
    """λ-independent pieces of the SEM-RE α precision on one sparsity pattern.

    ``BᵀB(λ) = DᵀAᵀAD = diag(c) − λ(M1 + M1ᵀ) + λ² M2`` with ``M1 = DᵀWD``
    and ``M2 = DᵀWᵀWD``.  Each term's values are stored aligned to the CSC
    structure of ``pattern`` (their union plus the diagonal), so
    ``precision`` assembles ``P(λ) = BᵀB/σ² + I/σ_α²`` with that exact
    structure and CHOLMOD's symbolic analysis is reused on every refactor.
    """

    pattern: sp.csc_matrix
    diag_vals: np.ndarray  # c_i on the diagonal
    m1s_vals: np.ndarray  # M1 + M1ᵀ
    m2_vals: np.ndarray  # M2
    eye_vals: np.ndarray  # I_N

    def precision(
        self, lam: float, sigma2: float, sigma_alpha2: float
    ) -> sp.csc_matrix:
        vals = (
            self.diag_vals - lam * self.m1s_vals + (lam * lam) * self.m2_vals
        ) / sigma2 + self.eye_vals / sigma_alpha2
        return sp.csc_matrix(
            (vals, self.pattern.indices, self.pattern.indptr),
            shape=self.pattern.shape,
        )

    def new_factor(self) -> CholmodFactor:
        """A CHOLMOD factor analyzed on ``pattern`` (one per chain)."""
        return CholmodFactor(self.pattern)


def _sem_re_alpha_structure(
    W_sparse: sp.csr_matrix, unit_idx: np.ndarray, N: int
) -> SemReAlphaStructure:
    """Precompute the sparse λ-independent terms of the SEM-RE α precision."""
    n = len(unit_idx)
    D = sp.csr_matrix((np.ones(n), (np.arange(n), unit_idx)), shape=(n, N))
    WD = sp.csr_matrix(W_sparse) @ D
    M1 = sp.csr_matrix(D.T @ WD)
    M1s = (M1 + M1.T).tocsr()
    M2 = sp.csr_matrix(WD.T @ WD)
    counts = np.bincount(unit_idx, minlength=N).astype(np.float64)

    # Union pattern with a diagonally dominant, hence SPD, value set for the
    # symbolic analysis.  abs() keeps entries from canceling to zero.
    S = (abs(M1s) + abs(M2)).tocsr()
    pattern = (S + sp.diags(np.asarray(S.sum(axis=1)).ravel() + 1.0)).tocsc()
    pattern.sort_indices()
    rows = pattern.indices
    cols = np.repeat(np.arange(N), np.diff(pattern.indptr))

    def _on_pattern(M: sp.spmatrix) -> np.ndarray:
        return np.asarray(sp.csr_matrix(M)[rows, cols], dtype=np.float64).ravel()

    return SemReAlphaStructure(
        pattern=pattern,
        diag_vals=_on_pattern(sp.diags(counts)),
        m1s_vals=_on_pattern(M1s),
        m2_vals=_on_pattern(M2),
        eye_vals=(rows == cols).astype(np.float64),
    )


def _sample_alpha_re(
    state: REGibbsState,
    cache: REGibbsCache,
    y: np.ndarray,
    X: np.ndarray,
    factor: CholmodFactor | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample α (unit random effects) from its conditional posterior.

    **SAR-RE**: diagonal, α_i | rest ~ N(τ_i (Dᵀr)_i / σ², τ_i) with
    r = y − ρWy − Xβ and τ_i = 1 / (c_i/σ² + 1/σ_α²).

    **SEM-RE**: the filter A = I − λW couples units, so
    α | rest ~ N(P⁻¹q/σ², P⁻¹) with the sparse precision
    P = DᵀAᵀAD/σ² + I/σ_α² and q = DᵀAᵀA r, r = y − Xβ; drawn with a
    CHOLMOD refactorization of ``factor`` on ``cache.sem_alpha.pattern``.
    """
    rho, sigma2, sigma_alpha2 = state.rho, state.sigma2, state.sigma_alpha2
    if cache.model_type == "sar":
        r = y - rho * cache.Wy - X @ state.beta
        r_sum = np.bincount(cache.unit_idx, weights=r, minlength=cache.N)
        tau2 = 1.0 / (cache.unit_counts / sigma2 + 1.0 / sigma_alpha2)
        return rng.normal(loc=tau2 * r_sum / sigma2, scale=np.sqrt(tau2))

    W = cache.W_sparse
    r = y - X @ state.beta
    Ar = r - rho * (W @ r)
    AtAr = Ar - rho * (W.T @ Ar)
    q = np.bincount(cache.unit_idx, weights=AtAr, minlength=cache.N)
    factor.factorize(cache.sem_alpha.precision(rho, sigma2, sigma_alpha2))
    return factor.sample(q / sigma2, rng=rng)


def _sample_sigma_alpha2(
    alpha: np.ndarray,
    sigma_alpha2: float,
    priors: REGibbsPriors,
    rng: np.random.Generator,
) -> float:
    """Draw σ_α² under the half-t prior.

    Prior σ_α ~ half-t_ν(0, A), written as the inverse-gamma scale mixture of
    Huang & Wand (2013)::

        σ_α² | a ~ Inv-Γ(ν/2, ν/a),    a ~ Inv-Γ(1/2, 1/A²)

    which keeps both conditionals conjugate::

        a | σ_α²     ~ Inv-Γ((ν+1)/2, ν/σ_α² + 1/A²)
        σ_α² | α, a  ~ Inv-Γ((N+ν)/2, Σα_i²/2 + ν/a)

    ``Inv-Γ(s, r)`` has density ∝ x^(-s-1) e^(-r/x), drawn as 1/Gamma(s, 1/r).
    """
    nu = priors.unit_effect_sd_nu
    A = priors.unit_effect_sd_scale
    a = 1.0 / rng.gamma((nu + 1.0) / 2.0, 1.0 / (nu / sigma_alpha2 + 1.0 / A**2))
    a_post = (len(alpha) + nu) / 2.0
    b_post = np.dot(alpha, alpha) / 2.0 + nu / a
    return 1.0 / rng.gamma(a_post, 1.0 / b_post)


def _noncentered_sigma_alpha(
    state: REGibbsState,
    cache: REGibbsCache,
    y: np.ndarray,
    X: np.ndarray,
    priors: REGibbsPriors,
    rng: np.random.Generator,
) -> None:
    """σ_α | α̃ with α̃ = α/σ_α held, then α = σ_α α̃ (in place).

    The residual ``r`` (``y − ρWy − Xβ`` for SAR-RE, ``A(y − Xβ)`` for
    SEM-RE with ``a`` filtered alike) is ``N(σ_α a, σ²I)`` with
    ``a = α̃[unit]``, a Gaussian likelihood in σ_α; the prior is the marginal
    half-t, and the Huang–Wand mixture variable is redrawn given σ_α² before
    its next use.
    """
    from .._utils._group_effects import noncentered_effect_sd

    sd = np.sqrt(state.sigma_alpha2)
    ct = state.alpha / sd
    a = ct[cache.unit_idx]
    if cache.model_type == "sar":
        r = y - state.rho * cache.Wy - X @ state.beta
    else:
        W = cache.W_sparse
        e = y - X @ state.beta
        r = e - state.rho * (W @ e)
        a = a - state.rho * (W @ a)
    s2 = state.sigma2
    new = noncentered_effect_sd(
        sd,
        float(a @ a) / s2,
        float(a @ r) / s2,
        priors.unit_effect_sd_scale,
        rng,
        nu=priors.unit_effect_sd_nu,
    )
    state.sigma_alpha2 = new * new
    state.alpha = new * ct


# ---------------------------------------------------------------------------
# ρ/λ | β, σ², σ_α², y with α integrated out
# ---------------------------------------------------------------------------


def _sar_re_rho_quadratic(
    beta: np.ndarray,
    sigma2: float,
    sigma_alpha2: float,
    y: np.ndarray,
    Wy: np.ndarray,
    X: np.ndarray,
    N: int,
    unit_idx: np.ndarray,
    unit_counts: np.ndarray,
) -> tuple[float, float, float]:
    """Coefficients ``(q0, q1, q2)`` of the SAR-RE ρ density's quadratic part.

    With ``e = y − Xβ`` and ``r = e − ρWy``, the α-integrated density is
    ``log|I − ρW| + q0 + q1·ρ + q2·ρ²`` (see the module docstring), where
    the quadratic combines ``−rᵀr/(2σ²)`` and ``Σ τ_i (Dᵀr)_i²/(2σ⁴)``.
    """
    e = y - X @ beta
    tau2 = 1.0 / (unit_counts / sigma2 + 1.0 / sigma_alpha2)
    De = np.bincount(unit_idx, weights=e, minlength=N)
    Dw = np.bincount(unit_idx, weights=Wy, minlength=N)
    s2, s4 = sigma2, sigma2 * sigma2
    q0 = -0.5 * (e @ e) / s2 + 0.5 * (tau2 @ (De * De)) / s4
    q1 = (e @ Wy) / s2 - (tau2 @ (De * Dw)) / s4
    q2 = -0.5 * (Wy @ Wy) / s2 + 0.5 * (tau2 @ (Dw * Dw)) / s4
    return q0, q1, q2


def _sem_re_lam_log_density(
    lam: float,
    beta: np.ndarray,
    sigma2: float,
    sigma_alpha2: float,
    y: np.ndarray,
    X: np.ndarray,
    W_sparse: sp.csr_matrix,
    logdet_fn: Callable[[float], float],
    N: int,
    unit_idx: np.ndarray,
    sem_alpha: SemReAlphaStructure,
    factor: CholmodFactor,
) -> float:
    """log p(λ | β, σ², σ_α², y) for SEM-RE with α integrated out.

    ``log|A| − ½ log|P(λ)| − rᵀAᵀAr/(2σ²) + qᵀP(λ)⁻¹q/(2σ⁴)`` with
    ``r = y − Xβ``, ``q = DᵀAᵀAr`` and the sparse precision
    ``P(λ) = DᵀAᵀAD/σ² + I/σ_α²`` (one CHOLMOD refactorization).
    """
    r = y - X @ beta
    Ar = r - lam * (W_sparse @ r)
    AtAr = Ar - lam * (W_sparse.T @ Ar)
    q = np.bincount(unit_idx, weights=AtAr, minlength=N)
    s2 = sigma2
    try:
        factor.factorize(sem_alpha.precision(lam, sigma2, sigma_alpha2))
        quad = 0.5 * (q @ factor.solve(q)) / (s2 * s2) - 0.5 * factor.logdet()
    except NotPositiveDefiniteError:
        return -np.inf  # λ at the edge of its support
    return logdet_fn(lam) - 0.5 * (Ar @ Ar) / s2 + quad


def _sample_rho_re_sar(
    state: REGibbsState,
    cache: REGibbsCache,
    y: np.ndarray,
    X: np.ndarray,
    rng: np.random.Generator,
    slice_state: SliceWidthState,
) -> float:
    """Slice sample ρ from p(ρ | β, σ², σ_α², y) for SAR-RE (α integrated out)."""
    q0, q1, q2 = _sar_re_rho_quadratic(
        state.beta,
        state.sigma2,
        state.sigma_alpha2,
        y,
        cache.Wy,
        X,
        cache.N,
        cache.unit_idx,
        cache.unit_counts,
    )

    def log_density(rho):
        return cache.logdet.value(rho) + q0 + rho * (q1 + rho * q2)

    new_rho, _, _, _ = slice_sample_1d_adaptive(
        log_density,
        state.rho,
        lower=cache.rho_lower,
        upper=cache.rho_upper,
        rng=rng,
        width_state=slice_state,
    )
    return new_rho


def _sample_lam_re_sem(
    state: REGibbsState,
    cache: REGibbsCache,
    y: np.ndarray,
    X: np.ndarray,
    factor: CholmodFactor,
    rng: np.random.Generator,
    slice_state: SliceWidthState,
) -> float:
    """Slice sample λ from p(λ | β, σ², σ_α², y) for SEM-RE (α integrated out)."""

    def log_density(lam):
        return _sem_re_lam_log_density(
            lam,
            state.beta,
            state.sigma2,
            state.sigma_alpha2,
            y,
            X,
            cache.W_sparse,
            cache.logdet.value,
            cache.N,
            cache.unit_idx,
            cache.sem_alpha,
            factor,
        )

    new_lam, _, _, _ = slice_sample_1d_adaptive(
        log_density,
        state.rho,
        lower=cache.rho_lower,
        upper=cache.rho_upper,
        rng=rng,
        width_state=slice_state,
    )
    return new_lam


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def initialize(
    y: np.ndarray, X: np.ndarray, cache: REGibbsCache, priors: REGibbsPriors
) -> REGibbsState:
    """Start from pooled least squares and the unit means of its residuals."""
    beta = cho_solve(cache.XtX_cho, X.T @ y)
    resid = y - X @ beta
    alpha = (
        np.bincount(cache.unit_idx, weights=resid, minlength=cache.N)
        / cache.unit_counts
    )
    within = resid - alpha[cache.unit_idx]
    return REGibbsState(
        beta=beta,
        sigma2=max(np.dot(within, within) / len(y), 1e-6),
        alpha=alpha,
        sigma_alpha2=max(np.var(alpha), 1e-6),
        rho=start_inside(0.0, priors.rho_lower, priors.rho_upper),
    )


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


class REChain:
    """One chain of the sampler, for :func:`~.._utils._sweeps.run_sweep_chains`."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        cache: REGibbsCache,
        priors: REGibbsPriors,
        rng: np.random.Generator,
    ):
        self.y, self.X, self.cache, self.priors, self.rng = y, X, cache, priors, rng
        self.state = initialize(y, X, cache, priors)
        self.width = SliceWidthState(w=0.1 * (cache.rho_upper - cache.rho_lower))
        self.factor = None if cache.sem_alpha is None else cache.sem_alpha.new_factor()
        self.spatial_name = "rho" if cache.model_type == "sar" else "lam"

    def set_logdet(self, logdet: Logdet) -> None:
        """Use ``logdet`` from here on."""
        self.cache = replace(self.cache, logdet=logdet)

    def sweep(self, tuning: bool) -> None:
        """One partially collapsed sweep, the six steps of the module docstring."""
        y, X, cache, priors = self.y, self.X, self.cache, self.priors
        state, rng = self.state, self.rng

        alpha = state.alpha[cache.unit_idx]
        if cache.model_type == "sar":
            r, X_f, XtX_f = y - state.rho * cache.Wy - alpha, X, cache.XtX
        else:
            r = y - alpha
            r = r - state.rho * (cache.W_sparse @ r)
            X_f = X - state.rho * (cache.W_sparse @ X)
            XtX_f = X_f.T @ X_f
        state.beta = _sample_beta_conjugate(r, X_f, XtX_f, state.sigma2, priors, rng)

        eps = _residual(state, cache, y, X)
        a_post = priors.sigma2_alpha + len(y) / 2
        b_post = priors.sigma2_beta + np.dot(eps, eps) / 2
        state.sigma2 = 1.0 / rng.gamma(a_post, 1.0 / b_post)

        state.sigma_alpha2 = _sample_sigma_alpha2(
            state.alpha, state.sigma_alpha2, priors, rng
        )
        if cache.model_type == "sar":
            state.rho = _sample_rho_re_sar(state, cache, y, X, rng, self.width)
        else:
            state.rho = _sample_lam_re_sem(
                state, cache, y, X, self.factor, rng, self.width
            )
        # Straight after the ρ/λ draw, which integrated α out.
        state.alpha = _sample_alpha_re(state, cache, y, X, self.factor, rng)
        _noncentered_sigma_alpha(state, cache, y, X, priors, rng)

    def draw(self, pointwise: bool) -> dict:
        """The current parameters and effects, and the pointwise log-likelihood
        given the effects, the Jacobian spread evenly over observations, if
        ``pointwise``."""
        state = self.state
        sigma = np.sqrt(state.sigma2)
        out = {
            self.spatial_name: state.rho,
            "beta": state.beta,
            "sigma": sigma,
            "unit_effect": state.alpha,
            "unit_effect_sd": np.sqrt(state.sigma_alpha2),
        }
        if pointwise:
            eps = _residual(state, self.cache, self.y, self.X)
            ll = (
                -0.5 * (eps / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)
            ) + self.cache.logdet.value(state.rho) / len(eps)
            out["log_lik"] = np.where(np.isfinite(ll), ll, -1e10)
        return out
