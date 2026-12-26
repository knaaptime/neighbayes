r"""Samplers for the reduced-form negative binomial, whose filter has no disturbance.

.. math::

    y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \qquad
    \mu = \exp\{A(\rho)^{-1} X\beta\}

The multiplier propagates the covariates only, and the dispersion :math:`\alpha`
carries the counts' own noise.  :mod:`._flow`, :mod:`._flow_exact` and
:mod:`._flow_structured_fe` sample the flow models; :mod:`._core` holds what they
share with the place-based panels of :mod:`..count_panel`.
"""

from ._core import ReducedGibbsPriors
from ._flow import (
    FlowReducedGibbsCache,
    FlowReducedGibbsPriors,
    FlowReducedGibbsState,
    run_chain_unrestricted,
)

__all__ = [
    "ReducedGibbsPriors",
    "FlowReducedGibbsCache",
    "FlowReducedGibbsPriors",
    "FlowReducedGibbsState",
    "run_chain_unrestricted",
]
