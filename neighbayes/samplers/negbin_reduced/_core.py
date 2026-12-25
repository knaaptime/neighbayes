r"""Pólya–Gamma Gibbs sampler for the *reduced-form* SAR-NB model.

Target posterior
----------------
.. math::

    y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \quad
    \mu_i = \exp(\eta_i), \quad
    \eta = (I - \rho W)^{-1} X \beta.

Parameters are :math:`(\beta, \rho, \alpha)`.  Unlike
:mod:`neighbayes.samplers.negbin`, the latent index :math:`\eta` is a
*deterministic* function of :math:`(\beta, \rho)` — there is no
:math:`\sigma`-noise term and no n-dimensional augmentation step.

Pólya–Gamma augmentation
------------------------
With auxiliary variables :math:`\omega_i \sim \mathrm{PG}(y_i + \alpha,
\psi_i)` where :math:`\psi_i = \eta_i - \log\alpha`, the NB
log-likelihood becomes quadratic in :math:`\psi` with working response
:math:`\kappa_i = (y_i - \alpha)/2`.  Writing
:math:`\tilde X = (I - \rho W)^{-1} X`, the conditional posterior of
:math:`\beta` is the conjugate Gaussian

.. math::

    \beta \mid \omega, \rho, \alpha, y \;\sim\; N(m_\beta, \Sigma_\beta), \\
    \Sigma_\beta^{-1} = \tilde X^\top \Omega \tilde X + V_0^{-1}, \\
    m_\beta = \Sigma_\beta \bigl(\tilde X^\top (\kappa + \omega \log\alpha)
                                  + V_0^{-1} \mu_0\bigr).

Sweep
-----
Four blocks per iteration:

1. **ω | β, ρ, α, y** — vectorized PG draw at :math:`\psi`.
2. **β | ω, ρ, α, y** — conjugate normal via the construction above.
   Requires building :math:`\tilde X = A_\rho^{-1} X` (one sparse LU
   factorization of :math:`A_\rho = I - \rho W` plus k triangular
   solves), then a :math:`k \times k` Cholesky.
3. **ρ | ω, α, y** — 1-D adaptive slice sampler on the
   **β-marginalized** conditional density.  With working response
   :math:`s_i = (y_i - \alpha) / (2\omega_i) + \log\alpha` and
   :math:`U(\rho) = A_\rho^{-1} X`, integrating out :math:`\beta\sim
   N(b_0, V_0)` gives :math:`s\mid\rho,\omega,\alpha \sim
   N(U b_0,\,\Omega^{-1} + U V_0 U^\top)`.  Via the matrix-determinant
   lemma / Woodbury identity with :math:`M(\rho) = V_0^{-1} + U^\top
   \Omega U` and :math:`r = s - U b_0`,

   .. math::

       \log p(\rho \mid \cdot)
         = -\tfrac{1}{2} \log |M(\rho)|
           - \tfrac{1}{2}\bigl(r^\top \Omega r
               - (U^\top \Omega r)^\top M^{-1} (U^\top \Omega r)\bigr)
           + \log p_0(\rho),

   up to terms independent of :math:`\rho`.  Marginalizing β inside
   the ρ update breaks the β–ρ posterior correlation that would
   otherwise dominate single-site ρ mixing.  No :math:`\log|A_\rho|`
   Jacobian appears (η is not being integrated out).
4. **α | y, η** — 1-D slice on :math:`\log\alpha` of the NB
   log-likelihood + Half-Student-t prior.  Reuses
   :func:`neighbayes.samplers.negbin._core._sample_alpha`.

Per-sweep cost is dominated by the :math:`\rho` slice: a candidate within the
Krylov basis' radius costs one Horner evaluation, and one outside it a
factorization of :math:`A_\rho` (:func:`make_sar_solver`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
import scipy.sparse as sp

from ...models.priors import ReducedGibbsPriors
from .._utils._beta_prior import priors_precision
from .._utils._polyagamma import sample_polyagamma
from .._utils._slice import (
    SliceWidthState,
    slice_sample_1d,
    slice_sample_1d_adaptive,
    update_slice_width,
)
from .._utils._sparse_solve import SarSolver, make_sar_solver
from .._utils._spatial_normal import _series_radius
from ..negbin._core import _nb_loglik_pointwise, _sample_alpha

# ---------------------------------------------------------------------------
# Shift-invert Krylov basis for fast ρ-slice evaluation
# ---------------------------------------------------------------------------

# Default Krylov degree and maximum |Δρ| for polynomial approximation.
# Beyond ``krylov_dmax`` (or the basis' own convergence radius) both backends
# fall back to a direct solve per slice candidate, so a wide dmax — with enough
# degree to keep the Horner approximation accurate — keeps those solves rare.
_KRYLOV_DEGREE_DEFAULT = 12
_KRYLOV_DMAX_DEFAULT = 0.4


class ReducedKrylovBasis(NamedTuple):
    """Precomputed shift-invert Krylov basis for fast ρ-slice evaluation.

    At a center point :math:`\\rho_c`, we factorize
    :math:`A_c = I - \\rho_c W` once and build the basis

    .. math::

        V_0 = A_c^{-1} X, \\quad
        V_{j+1} = A_c^{-1} (W V_j), \\quad j = 0, \\dots, m-1.

    For any nearby :math:`\\rho = \\rho_c + \\Delta\\rho` the
    β-marginalized slice density only needs

    .. math::

        U(\\rho) \\approx \\sum_{j=0}^{m} (\\Delta\\rho)^j V_j,

    which is a cheap ``einsum`` instead of a fresh factorization.
    The approximation error decays geometrically in :math:`m` as
    :math:`O((\\Delta\\rho \\|A_c^{-1} W\\|)^{m+1})`.

    Attributes
    ----------
    rho_basis : float
        Center point :math:`\\rho_c` at which the system was factored.
    V_stack : ndarray, shape (m+1, n, k)
        Krylov basis vectors stacked along axis 0.
    degree : int
        Krylov degree :math:`m` (number of correction terms beyond
        :math:`V_0`).
    """

    rho_basis: float
    V_stack: np.ndarray
    degree: int
    # Largest |Δρ| the series is trustworthy over at this center; see
    # _series_radius.  Consumers clamp their configured dmax to this.
    safe_dmax: float = _KRYLOV_DMAX_DEFAULT


def _build_krylov_basis(
    rho_c: float,
    X: np.ndarray,
    W_csc: sp.csc_matrix,
    solver: SarSolver,
    degree: int = _KRYLOV_DEGREE_DEFAULT,
) -> ReducedKrylovBasis:
    """Build a shift-invert Krylov basis at :math:`\\rho_c`.

    One factorization of ``I - rho_c W`` plus ``degree + 1`` solves with ``X``'s
    columns.
    """
    V_stack = np.empty((degree + 1, *X.shape))
    solver.factorize(rho_c)
    V_stack[0] = solver.solve(X)
    for j in range(degree):
        V_stack[j + 1] = solver.solve(W_csc @ V_stack[j])

    return ReducedKrylovBasis(
        rho_basis=rho_c,
        V_stack=V_stack,
        degree=degree,
        # Radius from the coefficients themselves (root test), not from W's
        # spectrum -- so no eigenvalue bounds are needed anywhere.
        safe_dmax=_series_radius(V_stack),
    )


def _eval_U_from_basis(
    basis: ReducedKrylovBasis,
    drho: float,
) -> np.ndarray:
    """Evaluate :math:`U(\\rho_c + \\Delta\\rho) \\approx \\sum (\\Delta\\rho)^j V_j`.

    Uses Horner's method for numerical stability.
    """
    # Horner: V_0 + drho*(V_1 + drho*(V_2 + ... + drho*V_m))
    result = basis.V_stack[basis.degree].copy()
    for j in range(basis.degree - 1, -1, -1):
        result = basis.V_stack[j] + drho * result
    return result


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ReducedGibbsState:
    """Mutable state for one chain of the reduced-form SAR-NB Gibbs sampler.

    Parameters
    ----------
    beta : ndarray, shape (k,)
        Regression coefficients.
    rho : float
        Spatial autoregressive parameter.
    alpha : float
        NB dispersion (NB2 parameterization; ``Var(y) = mu + mu^2 / alpha``).
    omega : ndarray, shape (n,)
        Pólya–Gamma auxiliary variables.
    """

    beta: np.ndarray
    rho: float
    alpha: float
    omega: np.ndarray


class ReducedGibbsCache(NamedTuple):
    """Constants reused across sweeps.

    Attributes
    ----------
    W_sparse : scipy.sparse.csr_matrix
        Row-standardized spatial weights (csr for fast matvec).
    W_csc : scipy.sparse.csc_matrix
        Same matrix in csc format, for the solver.
    rho_lower, rho_upper : float
        Support bounds for the ρ slice sampler.
    rho_adaptive_width : bool
        Whether to tune the ρ slice-sampler width during warmup.
    rho_slice_width_state : SliceWidthState
        Mutable width state for the adaptive ρ slice sampler.
    krylov_degree : int
        Krylov basis degree :math:`m` for the shift-invert polynomial
        approximation of :math:`(I - \\rho W)^{-1} X`.  Default 8.
        Set to 0 to disable Krylov acceleration (use exact solve per
        candidate, as in the legacy path).
    krylov_dmax : float
        Maximum :math:`|\\Delta\\rho|` for which the Krylov basis is
        used.  When a slice candidate falls outside this radius around
        the basis center, a fresh factorization is performed for
        that single candidate.  Default 0.15.
    W_eig_max : float
        Maximum absolute eigenvalue of W.  Used to compute eigenvalue
        bounds for the CG iterative solver:
        ``lam_min(A_rho) = 1 - rho * W_eig_max``.
        Default 1.0 (correct for row-standardized W).
    W_eig_min : float
        Minimum (real) eigenvalue of W.  Used to compute eigenvalue
        bounds for the CG iterative solver:
        ``lam_max(A_rho) = 1 - rho * W_eig_min``.
        Default -1.0 (correct for row-standardized W).
    n_rho_omega_cycles : int
        Number of (ω, ρ, β) Gibbs cycles per sweep.  At high ρ with
        large β₀, the ρ conditional mode shifts by ~2 posterior
        stds when ω is redrawn.  A single ω→ρ update leaves the
        chain lagging behind the mode, giving ESS ≈ 6.  Interleaving
        multiple ω→ρ→β cycles allows ρ to track the conditional
        mode, dramatically improving ESS.  Each cycle is a valid
        Gibbs update.  Default 1 (single cycle, original behavior).
        Set to 3–10 for data with high ρ and large β₀.
    krylov_reuse : bool
        When ``True`` (default), the Krylov basis built at the
        previous sweep's ρ is reused when |Δρ| <
        ``krylov_reuse_threshold``, skipping the factorization
        + ``(degree + 1)`` triangular solves that account for 27–47%
        of per-sweep time.  Measured reuse rates are 95–100%
        post-warmup, giving 1.7–5.3× end-to-end speedup.  When
        ``False``, the basis is rebuilt every sweep (legacy
        behavior).
    krylov_reuse_threshold : float
        Maximum |Δρ| for which the previous sweep's Krylov basis is
        reused, and never beyond the basis' own series radius
        (``safe_dmax``), outside which its Horner evaluation diverges.
        Default 0.15.
    """

    W_sparse: sp.csr_matrix
    W_csc: sp.csc_matrix
    rho_lower: float
    rho_upper: float
    rho_adaptive_width: bool = True
    rho_slice_width_state: Optional[SliceWidthState] = None
    krylov_degree: int = _KRYLOV_DEGREE_DEFAULT
    krylov_dmax: float = _KRYLOV_DMAX_DEFAULT
    W_eig_max: float = 1.0
    W_eig_min: float = -1.0
    n_rho_omega_cycles: int = 1
    krylov_reuse: bool = True
    krylov_reuse_threshold: float = 0.15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Gibbs block samplers
# ---------------------------------------------------------------------------


#: Ratio of the Pólya–Gamma working precision to the negative binomial's
#: Fisher information above which :func:`warn_pg_information` warns.
PG_INFORMATION_RATIO_WARN = 10.0


def pg_information_ratio(y, eta, alpha: float) -> float:
    r"""``Σ E[ω | y, η] / Σ I(η)``: the PG working precision over the NB's information.

    Given ``ω ~ PG(y + α, ψ)``, ``ψ = η − log α``, the working model's
    precision for ``η_i`` is ``E ω_i = (y_i + α) tanh(ψ_i/2) / (2ψ_i)``; the
    negative binomial's Fisher information is ``μ_i α / (μ_i + α)``.  Near one
    when ``α`` is near the counts' scale, the ratio grows as ``α`` leaves it
    in either direction, and with it the information the augmentation adds
    and the sweeps it takes to mix.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    eta = np.asarray(eta, dtype=np.float64).ravel()
    psi = np.clip(eta - np.log(alpha), -20.0, 20.0)
    small = np.abs(psi) < 1e-6
    tilt = np.where(small, 0.25, np.tanh(0.5 * psi) / (2.0 * np.where(small, 1.0, psi)))
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    return float(np.sum((y + alpha) * tilt) / np.sum(mu * alpha / (mu + alpha)))


def warn_pg_information(ratios, alpha: float, mean_count: float) -> None:
    """Warn when the chains' largest :func:`pg_information_ratio` is high."""
    import warnings

    ratio = float(np.max(ratios))
    if ratio <= PG_INFORMATION_RATIO_WARN:
        return
    warnings.warn(
        f"The Pólya–Gamma augmentation carries {ratio:.0f} times the negative "
        f"binomial's information about the log-means (at the end of warmup, "
        f"alpha = {alpha:.3g} against a mean count of {mean_count:.3g}), so the "
        "sampler will mix slowly.  The augmentation is tightest when alpha is "
        "near the counts' scale: with alpha far above the mean (counts close "
        "to Poisson) hold it with priors={'alpha_fixed': ...} at 10 to 20 times "
        "the mean; far below, the latent model (the default) has no Pólya–Gamma "
        "step.",
        UserWarning,
        stacklevel=3,
    )


def _sample_omega(
    y: np.ndarray,
    alpha: float,
    psi: np.ndarray,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Block 1: draw :math:`\\omega \\sim \\mathrm{PG}(y + \\alpha, \\psi)`.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Integer responses.
    alpha : float
        NB dispersion parameter.
    psi : ndarray, shape (n,)
        Current tilting :math:`\\psi = \\eta - \\log\\alpha`.

    Notes
    -----
    The shape parameter ``h = y + alpha`` is clamped to ``1e-3`` to avoid
    the ``polyagamma`` ``"alternate"`` method's rejection of values
    below :math:`\\sim 10^{-3}`.  The hybrid sampler (``method=None``)
    automatically selects the saddle approximation for large ``h``,
    which is O(1) per draw regardless of ``h`` magnitude.
    """
    h = np.maximum(y + alpha, 1e-3)
    # Clamp psi to prevent the PG rejection sampler from
    # hanging on extreme |z| values.  For |z| > 20 the tilting is
    # saturated (tanh(z/2) ≈ 1), so clipping has negligible effect.
    psi_clamped = np.clip(psi, -20.0, 20.0)
    return sample_polyagamma(h, psi_clamped, rng=rng)


def _sample_beta(
    beta_current: np.ndarray,
    Xtilde: np.ndarray,
    omega: np.ndarray,
    y: np.ndarray,
    alpha: float,
    priors: ReducedGibbsPriors,
    *,
    rng: np.random.Generator,
    rho: float = 0.0,
    intercept_col: int = 0,
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    r"""Block 2: conjugate Gaussian draw for :math:`\beta`.

    Given :math:`\tilde X = A_\rho^{-1} X` and PG weights :math:`\omega`,
    the posterior is

    .. math::

        \beta \mid \cdot \sim N(m_\beta, \Sigma_\beta), \\
        \Sigma_\beta^{-1} = \tilde X^\top \Omega \tilde X + V_0^{-1}, \\
        m_\beta = \Sigma_\beta \bigl(\tilde X^\top (\kappa + \omega \log\alpha)
                                      + V_0^{-1} \mu_0\bigr),

    where :math:`\kappa = (y - \alpha)/2`.

    **Intercept reparameterization.**  For row-standardized :math:`W`,
    the intercept column of :math:`\tilde X` equals :math:`\mathbf{1}/(1-\rho)`,
    creating strong :math:`\rho`–:math:`\beta_0` posterior correlation at
    high :math:`\rho`.  We reparameterize :math:`\delta_0 = \beta_0/(1-\rho)`
    so that the intercept enters :math:`\eta` directly as
    :math:`\delta_0 \cdot \mathbf{1}`, breaking the correlation.  The draw
    is in :math:`\delta`-space; we transform back via
    :math:`\beta_0 = \delta_0 (1-\rho)` before returning.

    Parameters
    ----------
    beta_current : ndarray, shape (k,)
        Current draw (used only as a fallback if the linear solve fails).
    Xtilde : ndarray, shape (n, k)
        :math:`A_\rho^{-1} X` at the current :math:`\rho`.
    omega : ndarray, shape (n,)
        PG weights.
    y : ndarray, shape (n,)
        Integer responses.
    alpha : float
        NB dispersion.
    priors : ReducedGibbsPriors
    rng : numpy.random.Generator
    rho : float, default 0.0
        Current spatial autoregressive parameter (used for intercept
        reparameterization).
    intercept_col : int, default 0
        Column index of the intercept in :math:`X`.  Set to ``-1`` to
        disable the reparameterization.

    Returns
    -------
    beta_new : ndarray, shape (k,)
    """
    k = Xtilde.shape[1]
    kappa = 0.5 * (y - alpha)
    # psi = eta + offset - log(alpha): the offset shifts log(alpha) unit by unit.
    log_alpha = np.log(alpha) - (0.0 if offset is None else offset)

    # Prior precision (k×k) and mean
    V0_inv, mu0, _ = _prior_precision_and_mean(priors, k)

    # --- Intercept reparameterization: δ₀ = β₀/(1−ρ) ---
    # Replace the intercept column of Xtilde (which is 1/(1−ρ) · 1)
    # with 1 · 1, so we sample δ₀ instead of β₀.
    # Prior on δ₀: N(μ₀/(1−ρ), σ₀²/(1−ρ)²) — precision scales by (1−ρ)².
    # For diffuse priors (σ₀ ≫ 1) this is negligible, but we apply it
    # correctly for correctness.
    reparam = intercept_col >= 0 and abs(rho) > 1e-8
    if reparam:
        scale = 1.0 - rho
        Xtilde_rp = Xtilde.copy()
        Xtilde_rp[:, intercept_col] = 1.0  # replace 1/(1−ρ)·1 with 1·1
        # Adjust prior for δ₀ = β₀/(1−ρ): β = Dδ, so δ's precision is D V₀⁻¹ D
        V0_inv_rp, mu0_rp = _reparam_prior(V0_inv, mu0, intercept_col, scale)
    else:
        Xtilde_rp = Xtilde
        V0_inv_rp, mu0_rp = V0_inv, mu0

    V0_inv_mu0 = V0_inv_rp @ mu0_rp

    # Σ_β^{-1} = X̃ᵀ Ω X̃ + V₀⁻¹
    # rhs = X̃ᵀ (κ + ω log α) + V₀⁻¹ μ₀
    Xt_omega = Xtilde_rp * omega[:, None]  # (n, k)
    Sigma_beta_inv = Xt_omega.T @ Xtilde_rp
    Sigma_beta_inv += V0_inv_rp

    rhs = Xtilde_rp.T @ (kappa + omega * log_alpha) + V0_inv_mu0

    # Posterior draw via Cholesky:
    #   Σ_β⁻¹ = L Lᵀ
    #   m_β   = Σ_β rhs       (solve L Lᵀ m = rhs)
    #   sample = m_β + L⁻ᵀ z  with z ~ N(0, I), since Cov(L⁻ᵀz) = (L Lᵀ)⁻¹ = Σ_β.
    from scipy.linalg import solve_triangular

    try:
        L = np.linalg.cholesky(Sigma_beta_inv)
    except np.linalg.LinAlgError:
        # First attempt failed — add a small ridge and retry.
        Sigma_beta_inv.flat[:: k + 1] += 1e-10
        try:
            L = np.linalg.cholesky(Sigma_beta_inv)
        except np.linalg.LinAlgError:
            # Posterior precision is numerically singular (can happen when
            # omega collapses to near-zero for extreme alpha).  Reuse the
            # previous beta draw rather than crashing the chain.
            return beta_current

    w = solve_triangular(L, rhs, lower=True)
    m_beta = solve_triangular(L.T, w, lower=False)
    z = rng.standard_normal(k)
    delta = solve_triangular(L.T, z, lower=False)
    result = m_beta + delta

    # Transform δ₀ back to β₀ = δ₀ · (1−ρ)
    if reparam:
        result[intercept_col] *= scale

    return result


def _prior_precision_and_mean(
    priors: ReducedGibbsPriors, k: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(V0_inv, mu0, log_det_V0)`` for the β prior, ``V0_inv`` its
    k×k precision (the full covariance when the priors carry one).

    ``log_det_V0`` is unused by the ρ slice (constant in :math:`\\rho`) but
    returned for completeness.
    """
    mu0, V0_inv, _ = priors_precision(priors, k)
    log_det_V0 = -float(np.linalg.slogdet(V0_inv)[1])
    return V0_inv, mu0, log_det_V0


def _reparam_prior(V0_inv, mu0, intercept_col, scale):
    """The prior on δ, β = Dδ with D = I but ``scale`` at the intercept:
    precision D V₀⁻¹ D and mean D⁻¹μ₀."""
    d = np.ones(V0_inv.shape[0])
    d[intercept_col] = scale
    mu0_rp = mu0.copy()
    mu0_rp[intercept_col] = mu0[intercept_col] / scale
    return V0_inv * d[:, None] * d[None, :], mu0_rp


def _rho_log_density_marginal(
    rho: float,
    omega: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    solver: SarSolver,
    alpha: float,
    V0_inv: np.ndarray,
    mu0: np.ndarray,
    rho_lower: float,
    rho_upper: float,
    *,
    basis: Optional[ReducedKrylovBasis] = None,
    krylov_dmax: float = _KRYLOV_DMAX_DEFAULT,
    intercept_col: int = 0,
    offset: Optional[np.ndarray] = None,
) -> float:
    r"""β-marginalized conditional log-density for the ρ slice.

    When a :class:`ReducedKrylovBasis` is provided and
    :math:`|\rho - \rho_c| \leq \texttt{krylov_dmax}`, the expensive
    solve is replaced by a cheap Horner evaluation of the
    shift-invert Krylov polynomial.  Otherwise ``solver`` factors
    :math:`I - \rho W`.

    **Intercept reparameterization.**  The intercept column of
    :math:`U = (I - \rho W)^{-1} X` is replaced with :math:`\mathbf{1}`,
    and the prior is adjusted for :math:`\delta_0 = \beta_0/(1-\rho)`.
    This breaks the :math:`\rho`–:math:`\beta_0` posterior correlation
    that causes ESS collapse at high :math:`\rho`.  Set
    ``intercept_col=-1`` to disable.
    """
    if rho <= rho_lower or rho >= rho_upper:
        return -np.inf

    # --- Compute U = (I - ρW)^{-1} X ---
    use_basis = (
        basis is not None
        and basis.degree > 0
        and abs(rho - basis.rho_basis) <= min(krylov_dmax, basis.safe_dmax)
    )
    if use_basis:
        drho = rho - basis.rho_basis
        U = _eval_U_from_basis(basis, drho)
    else:
        try:
            solver.factorize(rho)
            U = solver.solve(X)
        except (RuntimeError, ValueError):
            return -np.inf

    # --- Intercept reparameterization: δ₀ = β₀/(1−ρ) ---
    reparam = intercept_col >= 0 and abs(rho) > 1e-8
    if reparam:
        scale = 1.0 - rho
        U = U.copy()
        U[:, intercept_col] = 1.0  # replace 1/(1−ρ)·1 with 1·1
        V0_inv_rp, mu0_rp = _reparam_prior(V0_inv, mu0, intercept_col, scale)
    else:
        V0_inv_rp, mu0_rp = V0_inv, mu0

    # --- Working response and residual ---
    log_alpha = np.log(alpha) - (0.0 if offset is None else offset)
    kappa = 0.5 * (y - alpha)
    s = kappa / omega + log_alpha
    r = s - U @ mu0_rp

    # M = V0^{-1} + U^T Ω U  (k x k)
    Uw = U * omega[:, None]
    M = U.T @ Uw
    k = M.shape[0]
    M += V0_inv_rp

    v = Uw.T @ r  # = U^T Ω r

    try:
        L = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        M.flat[:: k + 1] += 1e-10
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return -np.inf

    from scipy.linalg import solve_triangular

    w = solve_triangular(L, v, lower=True)
    quad_pen = float(w @ w)
    rOr = float(np.dot(r, omega * r))
    log_det_M = 2.0 * float(np.sum(np.log(np.diag(L))))

    result = -0.5 * log_det_M - 0.5 * (rOr - quad_pen)
    # Jacobian correction for the intercept reparameterization:
    # β₀ = δ₀·(1−ρ), so |∂β/∂δ| = (1−ρ) and log|det J| = log(1−ρ).
    if reparam:
        result += np.log(scale)
    # Guard against nan from numerical overflow in the Krylov path
    # or near-singular matrices.  Returning -inf causes the slice
    # sampler to reject the candidate and shrink the interval.
    if not np.isfinite(result):
        return -np.inf
    return result


def _sample_rho(
    state: ReducedGibbsState,
    cache: ReducedGibbsCache,
    y: np.ndarray,
    X: np.ndarray,
    priors: ReducedGibbsPriors,
    *,
    rng: np.random.Generator,
    sweep_idx: int,
    tune: int,
    solver: SarSolver,
    basis: Optional[ReducedKrylovBasis] = None,
    intercept_col: int = 0,
    offset: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Block 3: 1-D adaptive slice on :math:`\\rho` with β marginalized.

    When ``basis`` is provided (``krylov_degree > 0``), the slice density
    is evaluated via the shift-invert Krylov polynomial instead of a
    fresh factorization per candidate.  The basis is built once per sweep
    at the current ρ and reused for all candidates within ``krylov_dmax``.
    """
    n, k = X.shape
    rho_lower = cache.rho_lower
    rho_upper = cache.rho_upper
    V0_inv, mu0, _ = _prior_precision_and_mean(priors, k)

    def log_density(rho: float) -> float:
        return _rho_log_density_marginal(
            rho=rho,
            omega=state.omega,
            y=y,
            X=X,
            solver=solver,
            alpha=state.alpha,
            V0_inv=V0_inv,
            mu0=mu0,
            rho_lower=rho_lower,
            rho_upper=rho_upper,
            basis=basis,
            krylov_dmax=cache.krylov_dmax,
            intercept_col=intercept_col,
            offset=offset,
        )

    if cache.rho_adaptive_width and cache.rho_slice_width_state is not None:
        width_state = cache.rho_slice_width_state
        log_dens_x0 = log_density(state.rho)
        rho_new, log_density_new, steps_left, steps_right = slice_sample_1d_adaptive(
            log_density=log_density,
            x0=state.rho,
            lower=rho_lower,
            upper=rho_upper,
            width_state=width_state,
            rng=rng,
            log_density_x0=log_dens_x0,
        )
        if sweep_idx < tune:
            update_slice_width(width_state, steps_left, steps_right)
    else:
        rho_new, log_density_new = slice_sample_1d(
            log_density=log_density,
            x0=state.rho,
            lower=rho_lower,
            upper=rho_upper,
            w=0.2,
            rng=rng,
        )
    return rho_new, log_density_new


# ---------------------------------------------------------------------------
# Chain runner
# ---------------------------------------------------------------------------


def run_chain(
    y: np.ndarray,
    X: np.ndarray,
    W_sparse: sp.csr_matrix,
    priors: ReducedGibbsPriors,
    cache: ReducedGibbsCache,
    init: ReducedGibbsState,
    draws: int,
    tune: int,
    thin: int = 1,
    rng: np.random.Generator | None = None,
    chain_id: int = 0,
    progress_manager: object | None = None,
    store_log_lik: bool = True,
    offset: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run one chain of the reduced-form SAR-NB PG-Gibbs sampler.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Integer responses.
    X : ndarray, shape (n, k)
        Design matrix (intercept column expected if desired).
    W_sparse : scipy.sparse.csr_matrix, shape (n, n)
        Row-standardized spatial weights matrix.
    priors : ReducedGibbsPriors
        Prior hyperparameters.
    cache : ReducedGibbsCache
        Precomputed constants for the sweep (sparsity formats, slice
        width state, …).
    init : ReducedGibbsState
        Initial state.
    draws, tune : int
        Post-warmup draws and warmup sweeps respectively.
    thin : int, default 1
        Keep every ``thin``-th post-warmup draw.
    rng : numpy.random.Generator, optional
        Per-chain random state.
    chain_id : int, default 0
        Index used by ``progress_manager``.
    progress_manager : object, optional
        ``run_chains``-style progress callback.
    offset : ndarray, shape (n,), optional
        Added to the log mean outside the filter: ``log mu = offset + eta``.

    Returns
    -------
    dict[str, np.ndarray]
        Posterior samples with keys ``rho``, ``beta``, ``alpha``,
        ``log_lik`` (each indexed by post-warmup draw), and
        ``pg_information_ratio`` at the end of warmup
        (:func:`pg_information_ratio`).
    """
    if rng is None:
        rng = np.random.default_rng()

    n, k = X.shape
    total_iters = tune + draws
    n_keep = draws // thin if thin > 0 else draws
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)

    rho_samples = np.empty(n_keep, dtype=np.float64)
    beta_samples = np.empty((n_keep, k), dtype=np.float64)
    alpha_samples = np.empty(n_keep, dtype=np.float64)
    log_lik_samples = np.empty((n_keep, n), dtype=np.float64) if store_log_lik else None

    state = ReducedGibbsState(
        beta=np.asarray(init.beta, dtype=np.float64).copy(),
        rho=float(init.rho),
        alpha=float(init.alpha),
        omega=np.asarray(init.omega, dtype=np.float64).copy(),
    )

    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    from ..negbin._core import GibbsState as _StructuralState

    # Whether to use Krylov acceleration (degree > 0) or exact solve per
    # candidate (degree == 0, legacy path).
    use_krylov = cache.krylov_degree > 0
    krylov_degree = cache.krylov_degree

    # Detect intercept column for reparameterization: find the first
    # column of X that is all ones.  This breaks the ρ–β₀ correlation
    # that causes ESS collapse at high ρ.  Set to -1 if none found.
    intercept_col = -1
    for _j in range(k):
        if np.all(X[:, _j] == 1.0):
            intercept_col = _j
            break

    # Built here, in the worker, because a factorization does not pickle.
    solver = make_sar_solver(cache.W_csc)

    # Per-chain Krylov basis cache for reuse across sweeps.
    _prev_basis = None
    _prev_rho = None

    for i in range(total_iters):
        # --- Build Krylov basis at current ρ (or factorize for legacy) ---
        if use_krylov:
            # Basis reuse: skip the factorization + (degree+1) solves when
            # ρ hasn't moved far since the last rebuild.  The Krylov basis
            # at ρ_c is valid (to Horner accuracy) for any ρ within
            # krylov_dmax of ρ_c, so a |Δρ| < threshold reuse is exact
            # within the same tolerance the slice sampler already relies on.
            if (
                cache.krylov_reuse
                and _prev_basis is not None
                # Only inside the basis' own series radius: beyond it the
                # Horner evaluation of U(ρ) diverges.
                and abs(state.rho - _prev_rho)
                < min(cache.krylov_reuse_threshold, _prev_basis.safe_dmax)
            ):
                basis = _prev_basis
            else:
                try:
                    basis = _build_krylov_basis(
                        state.rho, X, cache.W_csc, solver, krylov_degree
                    )
                except (RuntimeError, ValueError):
                    # I − ρW is singular or indefinite: fall back to ρ = 0.
                    state.rho = 0.0
                    basis = _build_krylov_basis(
                        0.0, X, cache.W_csc, solver, krylov_degree
                    )
                _prev_basis = basis
                _prev_rho = state.rho

            # η for the ω block: η = U(ρ_c) @ β.  When the basis was reused,
            # ρ ≠ ρ_basis so evaluate U(ρ) via the Horner polynomial.
            if abs(state.rho - basis.rho_basis) < 1e-12:
                eta = basis.V_stack[0] @ state.beta
            else:
                _drho_eta = state.rho - basis.rho_basis
                eta = _eval_U_from_basis(basis, _drho_eta) @ state.beta
        else:
            try:
                solver.factorize(state.rho)
            except (RuntimeError, ValueError):
                state.rho = 0.0
                solver.factorize(0.0)
            eta = solver.solve(X @ state.beta)
            basis = None

        psi = eta + off - np.log(state.alpha)

        # --- Block 1+2: (ω, ρ, β) cycles ---
        # At high ρ with large β₀, the ρ conditional is extremely
        # peaked (std ≈ 0.001) and its mode shifts by ~2 stds when ω
        # is redrawn.  A single ω→ρ update leaves the chain lagging
        # behind the conditional mode, giving ESS ≈ 6.  Interleaving
        # multiple ω→ρ→β cycles per sweep breaks the ω–ρ dependence
        # and allows ρ to move further.  Each cycle is a valid
        # Gibbs update.
        #
        # Structure: draw ω before the loop (using the η computed
        # above), then for each cycle do (ρ, β, ω).  After the β
        # draw, η = X̃@β is a cheap matvec — no iterative solve
        # needed.  The last cycle's X̃ and η are reused for the
        # α draw and log-likelihood, avoiding a redundant solve.
        _n_cycles = cache.n_rho_omega_cycles
        state.omega = _sample_omega(y, state.alpha, psi, rng=rng)
        Xtilde = None  # will be set by the last cycle

        for _cycle in range(_n_cycles):
            # --- ρ | ω, α, y (β marginalized) ---
            state.rho, _ = _sample_rho(
                state=state,
                cache=cache,
                y=y,
                X=X,
                priors=priors,
                rng=rng,
                sweep_idx=i,
                tune=tune,
                solver=solver,
                basis=basis,
                intercept_col=intercept_col,
                offset=off,
            )

            # --- β | ρ, ω, α, y ---
            # Compute X̃ = (I − ρW)⁻¹X at the new ρ.
            # Use Krylov eval when the basis is available and ρ is
            # within dmax — much cheaper than an iterative solve.
            _lam_at_max = 1.0 - state.rho * cache.W_eig_max
            _lam_at_min = 1.0 - state.rho * cache.W_eig_min
            _lam_min = min(_lam_at_max, _lam_at_min)
            _lam_max = max(_lam_at_max, _lam_at_min)
            if _lam_min <= 0:
                # ρ is too extreme — fall back to ρ = 0
                state.rho = 0.0
                _lam_min = 1.0
                _lam_max = 1.0
                Xtilde = X.copy()
            elif basis is not None:
                drho = state.rho - basis.rho_basis
                if abs(drho) <= min(cache.krylov_dmax, basis.safe_dmax):
                    Xtilde = _eval_U_from_basis(basis, drho)
                else:
                    solver.factorize(state.rho)
                    Xtilde = solver.solve(X)
            else:
                solver.factorize(state.rho)
                Xtilde = solver.solve(X)

            state.beta = _sample_beta(
                beta_current=state.beta,
                Xtilde=Xtilde,
                omega=state.omega,
                y=y,
                alpha=state.alpha,
                priors=priors,
                rng=rng,
                rho=state.rho,
                intercept_col=intercept_col,
                offset=off,
            )

            # η = X̃@β — cheap matvec, no solve needed.
            eta = Xtilde @ state.beta

            # Draw ω for the next cycle (or for the α draw if
            # this is the last cycle).  Placed after β so that
            # the next ω uses the correct η.
            if _cycle < _n_cycles - 1:
                psi = eta + off - np.log(state.alpha)
                state.omega = _sample_omega(y, state.alpha, psi, rng=rng)

        # --- Block 3 is done: β was drawn in the last cycle ---
        # Xtilde and eta are from the last cycle's β draw.

        # --- Block 4: α | y, η_new ---
        alpha_state = _StructuralState(
            eta=eta + off,
            beta=state.beta,
            rho=state.rho,
            alpha=state.alpha,
            omega=state.omega,
        )
        state.alpha = _sample_alpha(alpha_state, y, priors, rng=rng)
        if i == max(tune, 1) - 1:
            info_ratio = pg_information_ratio(y, eta + off, state.alpha)

        # --- Store post-warmup draw ---
        if i >= tune and (i - tune) % thin == 0:
            idx = (i - tune) // thin
            if idx < n_keep:
                rho_samples[idx] = state.rho
                beta_samples[idx] = state.beta
                alpha_samples[idx] = state.alpha
                if store_log_lik:
                    log_lik_samples[idx] = _nb_loglik_pointwise(
                        y, eta + off, state.alpha
                    )

        if progress_manager is not None:
            progress_manager.update(chain_id, i, tuning=i < tune)

    return {
        "rho": rho_samples,
        "beta": beta_samples,
        "alpha": alpha_samples,
        "log_lik": log_lik_samples,
        "pg_information_ratio": info_ratio,
    }
