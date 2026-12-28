"""The Gibbs sampler of the Gaussian panels with random unit effects.

:class:`REGibbs` runs it, on NumPy (:mod:`._core`) or JAX (:mod:`._jax`), under
the priors in :class:`REGibbsPriors`.  Both read the reduced model of
:mod:`._model`, which the Bayes factors share.
"""

from ...models.priors import REGibbsPriors
from ._estimation import REGibbs

__all__ = ["REGibbs", "REGibbsPriors"]
