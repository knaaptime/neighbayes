r"""Auxiliary-mixture Gibbs for the spatial-lag Poisson flows.

.. math::

    y_{ij} \sim \operatorname{Poisson}(\mu_{ij}), \qquad
    \log \mu = A(\rho)^{-1} X\beta + o,

with either flow filter of :mod:`~._filters`.  Each sweep draws
Frühwirth-Schnatter & Wagner's (2006) inter-arrival times and mixture
indicators (:mod:`._poisson_augment`), which leave a Gaussian working model, and then
the equation (:class:`~.._utils._glm_equation.MaterializedEquation`): each ρ by a
slice with β integrated out, then β.  The Poisson has no dispersion to draw.

Why not Pólya–Gamma
-------------------
Poisson admits no exact PG representation, and the obvious workaround (an NB
with α fixed large) degenerates precisely in the limit it is meant to
approximate: the PG conditional precision
:math:`E[\omega] = (\alpha/2\psi)\tanh(\psi/2)` diverges while the marginal
Fisher information stays at :math:`\mu`, so the Gibbs autocorrelation tends to
1.  Measured on this package's NB flow sampler against Poisson data, ESS falls
18× between α=10 and α=10⁴ and rhat reaches 1.80.  The augmentation here is
exact and its working precision converges to :math:`\mu`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .._utils._glm_equation import like_eta
from ._poisson_augment import build_augmented_index, draw_augmentation


class PoissonChain:
    """One chain of the Poisson sampler for an equation ``eq``.

    ``offset`` adds to the log mean outside the filter.
    """

    def __init__(self, y, eq, rng, offset=None):
        self.y, self.eq = like_eta(y, eq.eta), eq
        self.offset = like_eta(offset, eq.eta)
        self.rng = rng
        self.rows = build_augmented_index(self.y)

    @property
    def log_mean(self) -> np.ndarray:
        return self.eq.eta + self.offset

    def sweep(self, tuning: bool) -> None:
        s, precision = draw_augmentation(self.y, self.log_mean, self.rows, rng=self.rng)
        # A count has one Gaussian response, or two if positive, on its log mean:
        # together, one with their total precision and weighted mean.
        omega = np.bincount(self.rows.rows, weights=precision)
        z = np.bincount(self.rows.rows, weights=precision * s) / omega
        self.eq.update(None, z - self.offset, omega, self.rng, tuning)

    def draw(self, pointwise: bool) -> dict:
        """The equation's parameters; ``pointwise`` adds ``log_lik``."""
        out = self.eq.draw()
        if pointwise:
            out["log_lik"] = _poisson_loglik_pointwise(self.y, self.log_mean)
        return out


def _poisson_loglik_pointwise(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Pointwise Poisson log-likelihood at the given linear predictor."""
    eta = np.clip(eta, -30.0, 30.0)
    return y * eta - np.exp(eta) - gammaln(y + 1.0)
