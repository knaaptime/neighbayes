"""The aspatial ZINB panel's chain: unit and period effects in the count part.

Structural zeros are per period.  See :mod:`._core` for the sweep.
"""

from __future__ import annotations

import numpy as np

from .._utils._glm_equation import init_from_counts
from ..count_panel._core import CountPanelFE, panel_equation
from ..count_panel._filters import NoFilter
from ._core import ZINBChain, start_gamma


def zinb_panel_chain(y, X, Z, fe: CountPanelFE, priors, rng, offset=None) -> ZINBChain:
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
    return ZINBChain(y, zero, count, priors, rng, offset)
