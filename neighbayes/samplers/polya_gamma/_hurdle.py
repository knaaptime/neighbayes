r"""Pólya–Gamma Gibbs for the hurdle negative binomial.

.. math::

    P(y > 0) = \mathrm{logit}^{-1}(\eta^z), \qquad
    y \mid y > 0 \sim \mathrm{NB2}(e^{\eta + o}, \alpha) \text{ truncated at } 0,

with one equation for each part.  The parts share no parameter, so the likelihood
factorizes and each is sampled as its own model:

1. The zero part, on every cell: ``ω ~ PG(1, η^z)``, then its equation.
2. The count part, on the positive cells: the zeros the truncation missed and
   ``ω`` (:mod:`._truncated`), then its equation.
3. ``(level, log α)`` jointly on the truncated likelihood
   (:class:`._truncated.LevelAlphaMove`), or ``α`` alone when nothing carries a
   level; nothing when ``alpha_fixed`` holds it.

The aspatial panel (:mod:`._hurdle`) builds the equations on materialized designs and
the separable flow (:mod:`..flow._hurdle`) on ``n × n`` solves;
:class:`PGHurdleChain` sweeps either pair.
"""

from __future__ import annotations

import numpy as np

from .._utils._glm_equation import (
    CountPanelFE,
    NoFilter,
    init_from_counts,
    init_least_squares,
    like_eta,
    panel_equation,
)
from .._utils._polyagamma import logit_working_data
from ._truncated import (
    LevelAlphaMove,
    bernoulli_logit_loglik,
    hurdle_loglik_pointwise,
    sample_alpha_truncated,
    truncated_nb_eta_loglik,
    truncated_working_data,
)


class PGHurdleChain:
    """One chain of ``tune`` warmup sweeps: the equations ``zero`` and ``count``, and ``α``.

    ``offset`` adds to the count part's log mean; the zero part takes none.
    """

    def __init__(self, y, zero, count, priors, tune, rng, offset=None):
        self.zero, self.count = zero, count
        self.y, self.offset = like_eta(y, count.eta), like_eta(offset, count.eta)
        self.positive = self.y > 0
        if not self.positive.any():
            raise ValueError("A hurdle model needs at least one positive count.")
        self.y_pos, self.offset_pos = self.y[self.positive], self.offset[self.positive]
        self.priors, self.rng = priors, rng
        self.alpha = priors.alpha_start
        self.mover = LevelAlphaMove(tune, priors.alpha_sigma, priors.alpha_nu)
        self.it = 0

    def _count_eta(self) -> np.ndarray:
        """The log means of the positive cells."""
        return self.count.eta[self.positive] + self.offset_pos

    def sweep(self, tuning: bool) -> None:
        zero, count, rng = self.zero, self.count, self.rng
        positive, y, off, alpha = self.positive, self.y_pos, self.offset_pos, self.alpha
        z, omega = logit_working_data(positive.astype(np.float64), zero.eta, rng)
        zero.update(None, z, omega, rng, tuning)
        zero.exact_sd_move(lambda eta: bernoulli_logit_loglik(positive, eta), rng)

        # The working response is the log mean's less the offset.
        omega, z = truncated_working_data(y, self._count_eta(), alpha, rng)
        count.update(positive, z - off, omega, rng, tuning)
        count.exact_sd_move(
            lambda eta: truncated_nb_eta_loglik(y, eta[positive] + off, alpha), rng
        )
        if self.priors.alpha_fixed is None:
            self._level_and_alpha()
        self.it += 1

    def _level_and_alpha(self) -> None:
        eta, level = self._count_eta(), self.count.level_direction()
        if level is None:
            self.alpha = sample_alpha_truncated(
                self.alpha,
                self.y_pos,
                eta,
                alpha_sigma=self.priors.alpha_sigma,
                alpha_nu=self.priors.alpha_nu,
                rng=self.rng,
            )
            return
        v, log_prior, apply = level
        v = np.broadcast_to(v, self.y.shape)[self.positive]
        t, self.alpha = self.mover.step(
            self.it, self.y_pos, eta, v, log_prior, self.alpha, self.rng
        )
        apply(t)

    def draw(self, pointwise: bool) -> dict:
        """Both equations' parameters, the zero part's as ``*_zero``, and ``alpha``;
        ``pointwise`` adds ``log_lik``."""
        out = {f"{name}_zero": value for name, value in self.zero.draw().items()}
        out |= self.count.draw() | {"alpha": self.alpha}
        if pointwise:
            out["log_lik"] = hurdle_loglik_pointwise(
                self.y, self.zero.eta, self.count.eta + self.offset, self.alpha
            ).ravel()
        return out


def hurdle_panel_chain(
    y,
    X,
    Z,
    fe: CountPanelFE,
    fe_zero: CountPanelFE,
    priors,
    tune: int,
    rng,
    offset=None,
) -> PGHurdleChain:
    """The chain of the hurdle panel with count design ``X`` and zero design ``Z``.

    ``y``, ``X`` and ``Z`` are stacked time-first; each part's prior covers its
    coefficients and then its period effects.  The zero part starts at least
    squares on the logits of ``y > 0`` shrunk to ``(¼, ¾)``.
    """
    positive = np.asarray(y) > 0
    every = np.ones(len(y), bool)
    logits = np.where(positive, np.log(3.0), -np.log(3.0))
    theta_zero, c_zero = init_least_squares(logits, Z, fe_zero, every, rng)
    rows = positive if positive.sum() > X.shape[1] + fe.n_tau else every
    theta, c = init_from_counts(y, X, fe, rows, rng, offset=offset)
    zero = panel_equation(
        Z,
        NoFilter(),
        priors.beta_mu_zero,
        priors.beta_cov_zero,
        fe_zero,
        theta=theta_zero,
        c=c_zero,
    )
    count = panel_equation(
        X, NoFilter(), priors.beta_mu, priors.beta_cov, fe, theta=theta, c=c
    )
    return PGHurdleChain(y, zero, count, priors, tune, rng, offset)
