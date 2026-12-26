"""Gibbs sampler for the latent SAR and SEM negative binomial (:mod:`._core`).

Registers ``("count_latent", "cross_section")``, which the latent
:class:`~neighbayes.models.SARNegBin`, :class:`~neighbayes.models.SEMNegBin`
and :class:`~neighbayes.models.SDEMNegBin` share, on the NumPy and JAX
(:mod:`._jax`) backends.
"""

from .._registry import register
from ._core import LatentNegBinChain

__all__ = ["LatentNegBinChain"]


register(
    "count_latent",
    "cross_section",
    backends={"numpy", "jax"},
    options={"slice_width"},
)
