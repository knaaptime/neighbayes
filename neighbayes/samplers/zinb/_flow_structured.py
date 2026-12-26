"""The separable ZINB flow's chain on ``n × n`` solves.

Each part is a :class:`~..negbin_reduced._flow_structured_fe.StructuredEquation`;
pair and period effects enter the count part.  See :mod:`._core` for the sweep
and :mod:`._flow_structured_jax` for its JAX form.
"""

from __future__ import annotations

import numpy as np

from ..negbin_reduced._flow_structured_fe import StructuredEquation, jittered_rho
from ._core import ZINBChain, start_gamma


def zinb_flow_chain(
    y,
    X,
    Z,
    W,
    W_zero,
    T: int,
    priors,
    rng,
    *,
    pair_effects=None,
    period_effects=None,
    offset=None,
) -> ZINBChain:
    """The chain of a ZINB flow whose parts filter by ``W`` and ``W_zero``.

    ``y``, ``X`` and ``Z`` are stacked time-first over ``T`` periods of ``n²``
    flows, and ``priors`` is a :class:`~neighbayes.models.priors.CountGibbsPriors`.  The
    count part starts from the positive counts.
    """
    n = W.shape[0]
    positive = y > 0
    rows = positive if positive.sum() > X.shape[1] else np.ones(y.size, bool)
    target = np.log(y + 0.5) - (0.0 if offset is None else offset)
    beta = np.linalg.lstsq(X[rows], target[rows], rcond=None)[0]
    pairs = None
    if pair_effects is not None:
        Y = y.reshape(T, n, n)
        pairs = np.log(Y.mean(axis=0) + 0.5) - np.log(Y.mean() + 0.5)
    zero = StructuredEquation(
        Z,
        W_zero,
        n,
        T,
        priors.beta_mu_zero,
        priors.beta_cov_zero,
        init_beta=start_gamma(y, Z) + rng.normal(0.0, 0.1, size=Z.shape[1]),
        init_rho=jittered_rho(rng),
        rho_bounds=priors.rho_bounds_zero,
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
    return ZINBChain(y, zero, count, priors, rng, offset)
