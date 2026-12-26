r"""What the reduced-form count samplers share.

In the reduced form :math:`\eta = (I - \rho W)^{-1}X\beta` has no disturbance, so
given Pólya–Gamma weights :math:`\omega_i \sim \mathrm{PG}(y_i + \alpha, \eta_i -
\log\alpha)` the counts are a weighted regression on
:math:`(I - \rho W)^{-1}X` with working response
:math:`(y_i - \alpha)/(2\omega_i) + \log\alpha`.  This module holds the draw of
:math:`\omega`, the diagnostic for how much the augmentation slows the chain, the
Krylov basis that evaluates :math:`(I - \rho W)^{-1}X` near a factored
:math:`\rho`, and the flow sampler's draw of :math:`\beta`.

The place-based NumPy sweep is :mod:`..count_panel._core`; the flow sweep is
:mod:`._flow`, and the JAX sweeps are :mod:`._jax` and :mod:`._flow_jax`.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular

from ...models.priors import ReducedGibbsPriors
from .._utils._beta_prior import priors_precision
from .._utils._polyagamma import sample_polyagamma
from .._utils._sparse_solve import SarSolver
from .._utils._spatial_normal import _series_radius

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
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    r"""The flow sampler's conjugate draw of :math:`\beta` given the filtered design.

    :math:`\beta \sim N(m, P^{-1})` with :math:`P = \tilde X^\top \Omega \tilde X +
    V_0^{-1}` and :math:`Pm = \tilde X^\top\bigl(\tfrac12(y - \alpha) +
    \omega(\log\alpha - o)\bigr) + V_0^{-1}\mu_0`, with :math:`o` the offset.
    ``beta_current`` comes back when :math:`P` is numerically singular, which
    :math:`\omega` near zero at an extreme :math:`\alpha` can make it.
    """
    k = Xtilde.shape[1]
    _, P0, P0_mu0 = priors_precision(priors, k)
    log_alpha = np.log(alpha) - (0.0 if offset is None else offset)
    P = (Xtilde * omega[:, None]).T @ Xtilde + P0
    rhs = Xtilde.T @ (0.5 * (y - alpha) + omega * log_alpha) + P0_mu0
    try:
        L = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        P.flat[:: k + 1] += 1e-10
        try:
            L = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            return beta_current
    w = solve_triangular(L, rhs, lower=True)
    return solve_triangular(L.T, w + rng.standard_normal(k), lower=False)
