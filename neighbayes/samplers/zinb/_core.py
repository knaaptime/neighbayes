"""The zero allocation and the pointwise likelihood of the ZINB samplers.

Every NumPy ZINB sweep, reduced-form or flow-structured, draws its allocation
with :func:`_sample_z`; every backend stores :func:`_zinb_loglik_pointwise`.
"""

from __future__ import annotations

import numpy as np

from ..negbin._core import _nb_loglik_pointwise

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
    z = np.ones(len(y), dtype=np.int8)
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
