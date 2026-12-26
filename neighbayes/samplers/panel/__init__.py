"""The Gibbs sampler of the SAR and SEM panels with random unit effects.

:class:`REGibbs` runs it (:mod:`._re_core`) under the priors in
:class:`REGibbsPriors`.
"""

from ._re_core import REGibbsPriors
from ._re_estimation import REGibbs

__all__ = ["REGibbs", "REGibbsPriors"]
