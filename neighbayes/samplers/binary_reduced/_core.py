r"""NumPy reduced-form SAR logit and probit Gibbs sampler.

Binary analogue of the count sampler (:mod:`..count_panel._core`): the spatial
lag enters the *linear predictor*,

.. math::

    \eta = (I - \rho W)^{-1} X\beta, \qquad
    y_i \sim \mathrm{Bernoulli}(F(\eta_i)),

with :math:`F` the logistic or the normal distribution function.  No
:math:`|I - \rho W|` Jacobian enters: :math:`\eta` carries no disturbance.

Each sweep first makes the likelihood conditionally Gaussian in :math:`\eta`,
a weighted regression of the working response :math:`s = \kappa/\omega` with
weights :math:`\omega`:

* logit: :math:`\omega \sim \mathrm{PG}(1, \eta)` (Pólya–Gamma, Polson, Scott
  and Windle 2013), :math:`\kappa = y - \tfrac12`;
* probit: :math:`\omega = 1` and :math:`\kappa = z`, the utility
  :math:`z \sim N(\eta, 1)` truncated to the side of zero ``y`` fixes (Albert
  and Chib 1993).

:class:`~.._utils._glm_equation.MaterializedEquation` then draws :math:`\rho` with
:math:`\beta` integrated out, and then :math:`\beta`.
"""

from __future__ import annotations

import numba
import numpy as np
from scipy.special import log_ndtr

from .._utils._beta_prior import priors_precision
from .._utils._glm_equation import MaterializedEquation
from .._utils._polyagamma import sample_polyagamma
from .._utils._profile_start import GibbsStart
from ..binary_latent._core import _rtnorm_lower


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
