r"""NumPy reduced-form SAR logit and probit Gibbs sampler.

Binary analogue of the reduced-form SAR Negative-Binomial sampler
(:mod:`..negbin_reduced._core`): the spatial lag enters the *linear predictor*,

.. math::

    \eta = (I - \rho W)^{-1} X\beta, \qquad
    y_i \sim \mathrm{Bernoulli}(F(\eta_i)),

with :math:`F` the logistic or the normal distribution function, so —
exactly as in the reduced-form count model — the :math:`|I - \rho W|`
Jacobian cancels when :math:`\beta` is marginalized out and the ρ conditional
is Krylov-accelerable.  This module reuses the reduced-NB machinery almost
verbatim (the shift-invert Krylov basis, the solver for :math:`I - \rho W`, and
the adaptive slice sampler).

Each sweep first makes the likelihood conditionally Gaussian in :math:`\eta`,
a weighted regression of the working response :math:`s = \kappa/\omega` with
weights :math:`\omega`:

* logit: :math:`\omega \sim \mathrm{PG}(1, \eta)` (Pólya–Gamma, Polson, Scott
  and Windle 2013), :math:`\kappa = y - \tfrac12`;
* probit: :math:`\omega = 1` and :math:`\kappa = z`, the utility
  :math:`z \sim N(\eta, 1)` truncated to the side of zero ``y`` fixes (Albert
  and Chib 1993).

There is no dispersion parameter (hence no α slice).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numba
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr

from .._utils._beta_prior import priors_precision
from .._utils._glm_equation import MaterializedEquation
from .._utils._polyagamma import sample_polyagamma
from .._utils._profile_start import GibbsStart
from .._utils._slice import (
    slice_sample_1d,
    slice_sample_1d_adaptive,
    update_slice_width,
)
from .._utils._sparse_solve import SarSolver
from ..binary_latent._core import _rtnorm_lower
from ..negbin_reduced._core import (
    _KRYLOV_DMAX_DEFAULT,
    ReducedGibbsCache,
    ReducedKrylovBasis,
    _eval_U_from_basis,
    _prior_precision_and_mean,
    _reparam_prior,
)


@dataclass
class ReducedBinaryGibbsState:
    """Mutable state for one reduced-form SAR logit or probit Gibbs chain.

    Attributes
    ----------
    beta : ndarray, shape (k,)
        Regression coefficients.
    rho : float
        Spatial autoregressive parameter.
    omega : ndarray, shape (n,)
        The working weights: Pólya–Gamma variables (PG(1, η)) for the logit,
        ones for the probit.
    """

    beta: np.ndarray
    rho: float
    omega: np.ndarray


def _logit_loglik_pointwise(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Pointwise Bernoulli-logit log-likelihood ``y η − log(1 + e^η)``."""
    return y * eta - np.logaddexp(0.0, eta)


def _sample_omega(eta: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Block 1: draw :math:`\\omega \\sim \\mathrm{PG}(1, \\eta)` (Bernoulli)."""
    return sample_polyagamma(np.ones_like(eta), np.clip(eta, -20.0, 20.0), rng=rng)


def binary_loglik_pointwise(y: np.ndarray, eta: np.ndarray, link: str) -> np.ndarray:
    """Pointwise Bernoulli log-likelihood at ``eta`` under the logit or probit link."""
    if link == "logit":
        return _logit_loglik_pointwise(y, eta)
    return log_ndtr((2.0 * y - 1.0) * eta)


@numba.njit(cache=True)
def _signed_utilities(eta, y, rng):
    """``z_i ~ N(eta_i, 1)`` truncated to ``z_i > 0`` where ``y_i = 1``, else ``< 0``."""
    z = np.empty(eta.size)
    for i in range(eta.size):
        if y[i] > 0:
            z[i] = eta[i] + _rtnorm_lower(-eta[i], rng)
        else:
            z[i] = eta[i] - _rtnorm_lower(eta[i], rng)
    return z


def augment(
    link: str, eta: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The working weights ``omega`` and ``kappa = omega * s`` at ``eta`` (see the module)."""
    if link == "logit":
        return _sample_omega(eta, rng=rng), y - 0.5
    return np.ones_like(eta), _signed_utilities(eta, y, rng)


def _rho_log_density_marginal(
    rho: float,
    omega: np.ndarray,
    kappa: np.ndarray,
    X: np.ndarray,
    solver: SarSolver,
    V0_inv: np.ndarray,
    mu0: np.ndarray,
    rho_lower: float,
    rho_upper: float,
    *,
    basis: Optional[ReducedKrylovBasis] = None,
    krylov_dmax: float = _KRYLOV_DMAX_DEFAULT,
    intercept_col: int = 0,
) -> float:
    r"""β-marginalized conditional log-density of ρ for the reduced logit or probit.

    Identical Gaussian core to :func:`..negbin_reduced._core._rho_log_density_marginal`,
    with the working response :math:`s = \kappa/\omega` (see the module) and
    no ``log α`` offset.  The
    ``log|I − ρW|`` Jacobian cancels under β-marginalization, so the density is
    a plain Gaussian normalizing constant.  Candidates outside the Krylov radius
    fall back to a direct factorization of ``A_rho``.
    """
    if rho <= rho_lower or rho >= rho_upper:
        return -np.inf

    use_basis = (
        basis is not None
        and basis.degree > 0
        and abs(rho - basis.rho_basis) <= min(krylov_dmax, basis.safe_dmax)
    )
    if use_basis:
        U = _eval_U_from_basis(basis, rho - basis.rho_basis)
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
        U[:, intercept_col] = 1.0
        V0_inv_rp, mu0_rp = _reparam_prior(V0_inv, mu0, intercept_col, scale)
    else:
        V0_inv_rp, mu0_rp = V0_inv, mu0

    # The working response s = κ/ω (no log-α offset).
    s = kappa / omega
    r = s - U @ mu0_rp

    Uw = U * omega[:, None]
    M = U.T @ Uw
    k = M.shape[0]
    M += V0_inv_rp
    v = Uw.T @ r

    try:
        L = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        M.flat[:: k + 1] += 1e-10
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return -np.inf

    w = solve_triangular(L, v, lower=True)
    quad_pen = float(w @ w)
    rOr = float(np.dot(r, omega * r))
    log_det_M = 2.0 * float(np.sum(np.log(np.diag(L))))

    result = -0.5 * log_det_M - 0.5 * (rOr - quad_pen)
    if reparam:
        result += np.log(scale)
    if not np.isfinite(result):
        return -np.inf
    return result


def _sample_beta(
    beta_current: np.ndarray,
    Xtilde: np.ndarray,
    omega: np.ndarray,
    kappa: np.ndarray,
    priors,
    *,
    rng: np.random.Generator,
    rho: float = 0.0,
    intercept_col: int = 0,
) -> np.ndarray:
    r"""Block 2: conjugate Gaussian draw for :math:`\beta` (Bernoulli).

    Same posterior as the reduced-NB β draw with the module's :math:`\kappa`
    and no ``ω log α`` term:
    :math:`\Sigma_\beta^{-1} = \tilde X^\top \Omega \tilde X + V_0^{-1}`,
    :math:`m_\beta = \Sigma_\beta(\tilde X^\top \kappa + V_0^{-1}\mu_0)`.
    """
    k = Xtilde.shape[1]
    V0_inv, mu0, _ = _prior_precision_and_mean(priors, k)

    reparam = intercept_col >= 0 and abs(rho) > 1e-8
    if reparam:
        scale = 1.0 - rho
        Xtilde_rp = Xtilde.copy()
        Xtilde_rp[:, intercept_col] = 1.0
        V0_inv_rp, mu0_rp = _reparam_prior(V0_inv, mu0, intercept_col, scale)
    else:
        Xtilde_rp = Xtilde
        V0_inv_rp, mu0_rp = V0_inv, mu0

    Xt_omega = Xtilde_rp * omega[:, None]
    Sigma_beta_inv = Xt_omega.T @ Xtilde_rp
    Sigma_beta_inv += V0_inv_rp
    rhs = Xtilde_rp.T @ kappa + V0_inv_rp @ mu0_rp

    try:
        L = np.linalg.cholesky(Sigma_beta_inv)
    except np.linalg.LinAlgError:
        Sigma_beta_inv.flat[:: k + 1] += 1e-10
        try:
            L = np.linalg.cholesky(Sigma_beta_inv)
        except np.linalg.LinAlgError:
            return beta_current

    w = solve_triangular(L, rhs, lower=True)
    m_beta = solve_triangular(L.T, w, lower=False)
    z = rng.standard_normal(k)
    delta = solve_triangular(L.T, z, lower=False)
    result = m_beta + delta
    if reparam:
        result[intercept_col] *= scale
    return result


def _sample_rho(
    state: ReducedBinaryGibbsState,
    cache: ReducedGibbsCache,
    kappa: np.ndarray,
    X: np.ndarray,
    priors,
    *,
    rng: np.random.Generator,
    sweep_idx: int,
    tune: int,
    solver: SarSolver,
    basis: Optional[ReducedKrylovBasis] = None,
    intercept_col: int = 0,
) -> tuple[float, float]:
    """Block 3: 1-D adaptive slice on ρ with β marginalized."""
    n, k = X.shape
    rho_lower = cache.rho_lower
    rho_upper = cache.rho_upper
    V0_inv, mu0, _ = _prior_precision_and_mean(priors, k)

    def log_density(rho: float) -> float:
        return _rho_log_density_marginal(
            rho=rho,
            omega=state.omega,
            kappa=kappa,
            X=X,
            solver=solver,
            V0_inv=V0_inv,
            mu0=mu0,
            rho_lower=rho_lower,
            rho_upper=rho_upper,
            basis=basis,
            krylov_dmax=cache.krylov_dmax,
            intercept_col=intercept_col,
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


def run_chain(
    y: np.ndarray,
    X: np.ndarray,
    filt,
    priors,
    start: GibbsStart,
    draws: int,
    tune: int,
    *,
    link: str = "logit",
    thin: int = 1,
    rng: np.random.Generator | None = None,
    chain_id: int = 0,
    progress_manager: object | None = None,
    store_log_lik: bool = False,
) -> dict[str, np.ndarray]:
    """One chain of the reduced-form SAR logit or probit.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Zeros and ones.
    X : ndarray, shape (n, k)
    filt : SARFilter
        The spatial filter, which holds the support of ``rho``.
    priors : BinaryGibbsPriors
    start : GibbsStart

    Returns
    -------
    dict
        ``rho``, ``beta`` and the pointwise ``log_lik`` (``None`` unless stored),
        one row per kept draw.
    """
    rng = np.random.default_rng() if rng is None else rng
    n, k = X.shape
    mu0, prec0, _ = priors_precision(priors, k)
    eq = MaterializedEquation(
        X, filt, mu0, prec0, theta=start.beta, params={"rho": start.rho}, rng=rng
    )
    n_keep = draws // thin
    rho, beta = np.empty(n_keep), np.empty((n_keep, k))
    log_lik = np.empty((n_keep, n)) if store_log_lik else None

    for it in range(tune + draws):
        omega, kappa = augment(link, eq.eta, y, rng)
        eq.update(None, kappa / omega, omega, rng, it < tune)

        j, skipped = divmod(it - tune, thin)
        if 0 <= j < n_keep and not skipped:
            rho[j], beta[j] = eq.params["rho"], eq.theta
            if store_log_lik:
                log_lik[j] = binary_loglik_pointwise(y, eq.eta, link)
        if progress_manager is not None:
            progress_manager.update(chain_id, it, tuning=it < tune)

    return {"rho": rho, "beta": beta, "log_lik": log_lik}
