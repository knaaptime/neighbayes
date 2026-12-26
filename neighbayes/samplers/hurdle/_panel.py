"""The aspatial hurdle panel's chain: unit and period effects in both parts.

See :mod:`._core` for the sweep.
"""

from __future__ import annotations

import numpy as np

from .._utils._glm_equation import init_from_counts, init_least_squares
from ..count_panel._core import CountPanelFE, panel_equation
from ..count_panel._filters import NoFilter
from ._core import HurdleChain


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
) -> HurdleChain:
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
    return HurdleChain(y, zero, count, priors, tune, rng, offset)
