"""Gibbs sampler for the latent SAR and SEM logit and probit (:mod:`._core`).

Registers ``("binary_latent", "cross_section")``, which the latent
:class:`~neighbayes.models.SARLogit`, :class:`~neighbayes.models.SEMLogit`,
:class:`~neighbayes.models.SARProbit` and :class:`~neighbayes.models.SEMProbit`
and their SDEMs share, on the NumPy and JAX (:mod:`._jax`) backends.  The
logit's Kolmogorov scales come from ``augax`` on JAX and from
:mod:`neighbayes.samplers._utils._kolmogorov` on NumPy.
"""

from .._registry import register
from ._core import LatentBinaryChain

__all__ = ["LatentBinaryChain"]


register(
    "binary_latent",
    "cross_section",
    backends={"numpy", "jax"},
    options={"slice_width"},
)

# The panel: the sweep on I_T ⊗ W with the panel's unit and period effects,
# random or spatially correlated, on both backends.
register(
    "binary_latent",
    "panel",
    backends={"numpy", "jax"},
    options={"slice_width"},
)
