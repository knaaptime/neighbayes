"""The partially collapsed Gibbs sampler of the Gaussian SAR, SEM, SDM and SDEM models.

:class:`GaussianGibbs` runs it on NumPy (:mod:`._core`) or JAX (:mod:`._jax`), under
the priors in :class:`GaussianGibbsPriors`.
"""

from ._core import GaussianGibbsPriors
from ._estimation import GaussianGibbs

__all__ = ["GaussianGibbs", "GaussianGibbsPriors"]
