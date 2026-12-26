"""The separable hurdle flow's chain on ``n × n`` solves.

Each part is a :class:`~..negbin_reduced._flow_structured_fe.StructuredEquation`
with its own pair and period effects.  See :mod:`._core` for the sweep and
:mod:`._flow_structured_jax` for its JAX form.
"""

from __future__ import annotations

import numpy as np

from ..negbin_reduced._flow_structured_fe import StructuredEquation, jittered_rho
from ._core import HurdleChain


def _start_logits(d, n, T, Z, pair):
    """Starting γ (least squares on shrunk logits) and binary pair effects."""
    target = np.where(d > 0, np.log(3.0), -np.log(3.0))
    g0 = np.linalg.lstsq(Z, target, rcond=None)[0] if Z.shape[1] else np.zeros(0)
    C0 = None
    if pair:
        R = (target - Z @ g0).reshape(T, n, n)
        C0 = R.mean(axis=0)
    return g0, C0


def hurdle_flow_chain(
    y,
    X,
    Z,
    W,
    W_zero,
    T: int,
    priors,
    tune: int,
    rng,
    *,
    pair_effects=None,
    period_effects=None,
    pair_effects_zero=None,
    period_effects_zero=None,
    offset=None,
) -> HurdleChain:
    """The chain of a hurdle flow whose parts filter by ``W`` and ``W_zero``.

    ``y``, ``X`` and ``Z`` are stacked time-first over ``T`` periods of ``n²``
    flows, and ``priors`` is a :class:`~neighbayes.models.priors.CountGibbsPriors`.  The
    count part starts from the positive counts.
    """
    n = W.shape[0]
    positive = y > 0
    if not positive.any():
        raise ValueError("A hurdle model needs at least one positive count.")
    gamma, pairs_zero = _start_logits(positive, n, T, Z, pair_effects_zero is not None)
    rows = positive if positive.sum() > X.shape[1] else np.ones(y.size, bool)
    target = np.log(y + 0.5) - (0.0 if offset is None else offset)
    beta = np.linalg.lstsq(X[rows], target[rows], rcond=None)[0]
    pairs = None
    if pair_effects is not None:
        seen = positive.reshape(T, n, n).sum(axis=0)
        total = y.reshape(T, n, n).sum(axis=0)
        mean = np.where(seen > 0, total / np.maximum(seen, 1), 1.0)
        pairs = np.log(mean) - np.log(y[positive].mean())
    zero = StructuredEquation(
        Z,
        W_zero,
        n,
        T,
        priors.beta_mu_zero,
        priors.beta_cov_zero,
        init_beta=gamma + rng.normal(0.0, 0.1, size=gamma.size),
        init_rho=jittered_rho(rng),
        rho_bounds=priors.rho_bounds_zero,
        pair_effects=pair_effects_zero,
        period_effects=period_effects_zero,
        C_init=pairs_zero,
    )
    count = StructuredEquation(
        X,
        W,
        n,
        T,
        priors.beta_mu,
        priors.beta_cov,
        init_beta=beta + rng.normal(0.0, 0.1, size=beta.size),
        init_rho=jittered_rho(rng),
        rho_bounds=priors.rho_bounds,
        pair_effects=pair_effects,
        period_effects=period_effects,
        C_init=pairs,
    )
    return HurdleChain(y, zero, count, priors, tune, rng, offset)
