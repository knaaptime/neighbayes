r"""Pólya–Gamma Gibbs for the zero-inflated negative binomial.

.. math::

    z \sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\eta^z)), \qquad
    y \mid z = 1 \sim \mathrm{NB2}(e^{\eta + o}, \alpha), \quad y \mid z = 0 = 0,

with one equation for each part.  The aspatial panel (:mod:`._zinb`) builds them
on materialized designs and the separable flow (:mod:`..flow._zinb`) on
``n × n`` solves; :class:`PGZINBChain` sweeps either pair.
"""

from __future__ import annotations

import numpy as np

from .._utils._count_loglik import zinb_count_eta_loglik
from .._utils._glm_equation import (
    CountPanelFE,
    NoFilter,
    const_col,
    init_from_counts,
    like_eta,
    panel_equation,
)
from .._utils._polyagamma import logit_working_data
from ._negbin import _nb_loglik_pointwise, _sample_alpha, _sample_omega


class PGZINBChain:
    """One chain: the equations ``zero`` and ``count``, the allocation and ``α``.

    ``offset`` adds to the count part's log mean; the zero part takes none.
    """

    def __init__(self, y, zero, count, priors, rng, offset=None):
        self.zero, self.count = zero, count
        self.y, self.offset = like_eta(y, count.eta), like_eta(offset, count.eta)
        self.priors, self.rng = priors, rng
        self.alpha = priors.alpha_start
        coin = rng.binomial(1, 0.5, size=self.y.shape)
        self.active = np.where(self.y > 0, 1, coin) == 1

    @property
    def log_mean(self) -> np.ndarray:
        return self.count.eta + self.offset

    def sweep(self, tuning: bool) -> None:
        zero, count, rng, alpha = self.zero, self.count, self.rng, self.alpha
        z, omega = logit_working_data(self.active, zero.eta, rng)
        zero.update(None, z, omega, rng, tuning)
        self.active = active = (
            _sample_z(self.y, self.log_mean, zero.eta, alpha, rng=rng) == 1
        )
        if not active.any():
            return
        # The structural zeros are not in the count part's likelihood: it sees
        # the active cells only.
        y, off = self.y[active], self.offset[active]
        omega = _sample_omega(y, alpha, self.log_mean[active] - np.log(alpha), rng=rng)
        z = 0.5 * (y - alpha) / omega + np.log(alpha) - off
        count.update(active, z, omega, rng, tuning)
        count.exact_sd_move(
            lambda eta: zinb_count_eta_loglik(
                self.y, zero.eta, eta + self.offset, alpha
            ),
            rng,
        )
        self.alpha = _sample_alpha(
            alpha, y, self.log_mean[active], self.priors, rng=rng
        )

    def draw(self, pointwise: bool) -> dict:
        """Both equations' parameters, the zero part's as ``*_zero``, and ``alpha``;
        ``pointwise`` adds ``log_lik``."""
        out = {f"{name}_zero": value for name, value in self.zero.draw().items()}
        out |= self.count.draw() | {"alpha": self.alpha}
        if pointwise:
            out["log_lik"] = _zinb_loglik_pointwise(
                self.y, self.zero.eta, self.log_mean, self.alpha
            ).ravel()
        return out


def start_gamma(y, Z) -> np.ndarray:
    """Starting zero-part coefficients: 0, and the intercept at 1.5 times the share
    of positive counts."""
    share = float(np.clip((np.asarray(y) > 0).mean() * 1.5, 0.05, 0.95))
    gamma = np.zeros(Z.shape[1])
    j, value = const_col(Z)
    if j is not None:
        gamma[j] = np.log(share / (1.0 - share)) / value
    return gamma


# ---------------------------------------------------------------------------
# expit helper (avoid scipy dependency)
# ---------------------------------------------------------------------------


def _expit(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


# ---------------------------------------------------------------------------
# Zero allocation
# ---------------------------------------------------------------------------


def _sample_z(
    y: np.ndarray,
    eta_cnt: np.ndarray,
    eta_sel: np.ndarray,
    alpha: float,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw latent zero-allocation indicators z_i.

    For y_i > 0: z_i = 1 (only count process generates positives).
    For y_i = 0:
      π_i = expit(η^sel_i)     (activation probability)
      p_nb_zero = (α/(exp(η^cnt_i)+α))^α  (NB probability of zero)
      P(z=1 | y=0) = π_i · p_nb_zero / (π_i · p_nb_zero + (1 - π_i))

    Parameters
    ----------
    y : ndarray of shape (n,)
        Observed counts.
    eta_cnt : ndarray of shape (n,)
        Count log-intensity.
    eta_sel : ndarray of shape (n,)
        Selection log-odds.
    alpha : float
        NB dispersion.
    rng : numpy.random.Generator
        Random state.

    Returns
    -------
    z : ndarray of shape (n,)
        Binary indicators. z_i = 1 means observation i contributes
        to the count equation.
    """
    z = np.ones(y.shape, dtype=np.int8)
    zero_mask = y == 0
    if not np.any(zero_mask):
        return z

    pi = _expit(eta_sel[zero_mask])

    # Numerically stable NB zero probability
    log_p_nb_zero = alpha * np.log(alpha / (np.exp(eta_cnt[zero_mask]) + alpha))
    p_nb_zero = np.exp(np.clip(log_p_nb_zero, -700, 0))

    # Posterior probability z=1 given y=0
    numerator = pi * p_nb_zero
    denominator = numerator + (1.0 - pi)
    # Avoid division by zero (when both numerator and denominator → 0)
    p_z1 = np.where(denominator > 0, numerator / denominator, 0.0)
    p_z1 = np.clip(p_z1, 0.0, 1.0)

    z[zero_mask] = rng.binomial(1, p_z1).astype(np.int8)
    return z


# ---------------------------------------------------------------------------
# Pointwise log-likelihood (for DataTree)
# ---------------------------------------------------------------------------


def _zinb_loglik_pointwise(
    y: np.ndarray,
    eta_sel: np.ndarray,
    eta_cnt: np.ndarray,
    alpha: float | np.ndarray,
) -> np.ndarray:
    r"""Marginal ZINB pointwise log-pmf, latent allocation integrated out.

    .. math::

        \log p(y_i \mid \eta^{sel}_i, \eta^{cnt}_i, \alpha) =
        \begin{cases}
          \log\!\big[\pi_i\,\mathrm{NB}(0; \mu_i, \alpha) + (1-\pi_i)\big]
            & y_i = 0 \\
          \log \pi_i + \log \mathrm{NB}(y_i; \mu_i, \alpha) & y_i > 0
        \end{cases}

    with :math:`\pi_i = \mathrm{logit}^{-1}(\eta^{sel}_i)` and
    :math:`\mu_i = \exp(\eta^{cnt}_i)`.

    This is the density of the **observed** count.  The Gibbs sweep's
    conditional quantity — ``NB(y)·1(z=1)`` plus a Bernoulli term for
    ``d = 1(y > 0)`` — is *not* a predictive density (it conditions on the
    imputed ``z``, and ``d`` is a deterministic function of ``y``, so the
    Bernoulli term double-counts), and storing it invalidates LOO/WAIC.

    Broadcasts, so both backends can call it: ``eta_sel``/``eta_cnt`` may
    carry a leading draw axis with ``alpha`` shaped ``(n_draws, 1)``.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Observed counts.
    eta_sel : ndarray
        Selection log-odds, broadcastable against ``y``.
    eta_cnt : ndarray
        Count log-intensity, broadcastable against ``y``.
    alpha : float or ndarray
        NB dispersion, broadcastable against ``y``.

    Returns
    -------
    ndarray
        Pointwise log-likelihood, broadcast shape of the inputs.
    """
    log_pi = -np.logaddexp(0.0, -eta_sel)
    log_1m_pi = -np.logaddexp(0.0, eta_sel)
    # At y = 0 this evaluates to log NB(0; mu, alpha) = alpha·log(alpha/(mu+alpha)).
    ll_nb = _nb_loglik_pointwise(y, np.clip(eta_cnt, -30.0, 30.0), alpha)
    return np.where(
        y > 0,
        log_pi + ll_nb,
        np.logaddexp(log_pi + ll_nb, log_1m_pi),
    )


def zinb_panel_chain(
    y, X, Z, fe: CountPanelFE, priors, rng, offset=None
) -> PGZINBChain:
    """The chain of the ZINB panel with count design ``X`` and zero design ``Z``.

    ``y``, ``X`` and ``Z`` are stacked time-first; ``priors.beta_*`` cover the
    coefficients and then the period effects.  The count part starts from the
    positive counts, the zeros being partly structural.
    """
    gamma = start_gamma(y, Z) + rng.normal(0.0, 0.1, size=Z.shape[1])
    positive = np.asarray(y) > 0
    enough = positive.sum() > X.shape[1] + fe.n_tau
    rows = positive if enough else np.ones(len(y), bool)
    theta, c = init_from_counts(y, X, fe, rows, rng, offset=offset)
    zero = panel_equation(
        Z,
        NoFilter(),
        priors.beta_mu_zero,
        priors.beta_cov_zero,
        CountPanelFE(),
        theta=gamma,
        c=None,
    )
    count = panel_equation(
        X, NoFilter(), priors.beta_mu, priors.beta_cov, fe, theta=theta, c=c
    )
    return PGZINBChain(y, zero, count, priors, rng, offset)
