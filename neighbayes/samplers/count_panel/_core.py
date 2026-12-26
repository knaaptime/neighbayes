r"""Counts whose log mean is one equation: the negative binomial's Gibbs chain.

.. math::

    \eta = (I_T \otimes A(\rho))^{-1} X\beta + D_g c + D_\tau \tau + o,
    \qquad c \sim N(\mu, \sigma^2 I), \qquad y \sim \mathrm{NB2}(e^\eta, \alpha),

stacked time-first over ``T`` periods of ``N`` groups (spatial units, or
origin–destination pairs), a cross-section being one period.  The filter is one
of :mod:`._filters`: none for the aspatial models, the only ones with group
effects ``c``, or the unrestricted flow filter.  Period effects join the
coefficient block ``θ = (β, τ)``, and ``o`` is the model's offset.

**Sweep** (partially collapsed Gibbs):

1. Pólya–Gamma ``ω ~ PG(y + α, η − log α)``, leaving a Gaussian working model.
2. The equation (:class:`~.._utils._glm_equation.MaterializedEquation`): each ρ
   by a slice with ``θ`` integrated out; ``(θ, c)`` jointly, ``θ`` with ``c``
   integrated out through the ω-weighted within transform of
   :mod:`~.._utils._group_effects`; then the effects' sd, centered and
   non-centered (interweaving, so σ mixes at small T), the latter again on the
   exact NB likelihood.
3. ``α`` by a slice on ``log α``, unless ``alpha_fixed`` holds it.

The filtered design is materialized, so this suits unrestricted flows of
moderate ``n``; the separable NB flow has a sampler of its own
(:mod:`~..negbin_reduced._flow_exact`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ...models.priors import CountGibbsPriors
from .._utils._beta_prior import beta_prior_precision
from .._utils._count_loglik import nb_eta_loglik
from .._utils._glm_equation import MaterializedEquation, init_from_counts
from .._utils._group_effects import GroupEffects
from ..negbin._core import (
    _nb_loglik_pointwise,
    _sample_alpha,
    _sample_omega,
    pg_information_ratio,
)


@dataclass
class CountPanelFE:
    """Effects of the rows of a time-first stacked design.

    ``groups`` holds the random effects, one per unit or pair, and ``D_tau`` the
    ``(N·T, n_tau)`` period dummies.
    """

    groups: Optional[GroupEffects] = None
    D_tau: Optional[np.ndarray] = None

    @property
    def n_tau(self) -> int:
        return 0 if self.D_tau is None else self.D_tau.shape[1]


def panel_equation(X, filt, mu, cov, fe, *, theta, c, rho=None) -> MaterializedEquation:
    """The equation of design ``X`` under the prior ``N(mu, cov)`` on ``θ``."""
    mu, precision, _ = beta_prior_precision(mu, None, cov, X.shape[1] + fe.n_tau)
    return MaterializedEquation(
        X, filt, mu, precision, fe, theta=theta, c=c, params=rho
    )


def like_eta(values, eta) -> np.ndarray:
    """``values``, stacked like the counts, in the shape of ``eta``; zeros for ``None``."""
    if values is None:
        return np.zeros(eta.shape)
    return np.asarray(values, dtype=np.float64).reshape(eta.shape)


class NegBinChain:
    """One chain of the NB2 sampler for an equation ``eq``.

    ``offset`` adds to the log mean outside the filter.
    """

    def __init__(self, y, eq, priors: CountGibbsPriors, rng, offset=None):
        self.y, self.eq = like_eta(y, eq.eta), eq
        self.offset = like_eta(offset, eq.eta)
        self.priors, self.rng = priors, rng
        self.alpha = priors.alpha_start

    @property
    def log_mean(self) -> np.ndarray:
        return self.eq.eta + self.offset

    def sweep(self, tuning: bool) -> None:
        y, off, alpha, rng = self.y, self.offset, self.alpha, self.rng
        # The Pólya–Gamma tilt is on the log mean; the equation's working
        # response is the log mean's less the offset.
        omega = _sample_omega(y, alpha, self.log_mean - np.log(alpha), rng=rng)
        z = 0.5 * (y - alpha) / omega + np.log(alpha) - off
        self.eq.update(None, z, omega, rng, tuning)
        self.eq.exact_sd_move(lambda eta: nb_eta_loglik(y, eta + off, alpha), rng)
        self.alpha = _sample_alpha(alpha, y, self.log_mean, self.priors, rng=rng)

    def draw(self, pointwise: bool) -> dict:
        """The equation's parameters and ``alpha``; ``pointwise`` adds ``log_lik``."""
        out = self.eq.draw() | {"alpha": self.alpha}
        if pointwise:
            out["log_lik"] = _nb_loglik_pointwise(self.y, self.log_mean, self.alpha)
        return out

    def information_ratio(self) -> float:
        """:func:`~..negbin._core.pg_information_ratio` at the current state."""
        return pg_information_ratio(self.y, self.log_mean, self.alpha)


def count_equation(y, X, filt, fe, priors, rng, offset=None) -> MaterializedEquation:
    """The log-mean equation of ``y``, started at least squares on ``log(y + ½)``.

    ``priors.beta_*`` cover the coefficients and then the period effects.
    """
    rho = filt.init(rng)
    every = np.ones(len(y), bool)
    theta, c = init_from_counts(y, X, fe, every, rng, offset=offset)
    return panel_equation(
        X, filt, priors.beta_mu, priors.beta_cov, fe, theta=theta, c=c, rho=rho
    )
