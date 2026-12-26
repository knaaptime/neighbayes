"""Gibbs sampler for the SAR and SEM negative binomial (:mod:`._core`).

Registers ``("count", "cross_section")``, which the
:class:`~neighbayes.models.SARNegBin`, :class:`~neighbayes.models.SEMNegBin`
and :class:`~neighbayes.models.SDEMNegBin` share, on the NumPy and JAX
(:mod:`._jax`) backends.
"""

from .._registry import register
from ._core import NegBinChain

__all__ = ["NegBinChain"]


register(
    "count",
    "cross_section",
    backends={"numpy", "jax"},
    options={"slice_width"},
)
