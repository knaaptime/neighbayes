"""Gibbs sampler for the SAR and SEM logit and probit (:mod:`._core`).

Registers ``("binary", "cross_section")``, which the
:class:`~neighbayes.models.SARLogit`, :class:`~neighbayes.models.SEMLogit`,
:class:`~neighbayes.models.SARProbit` and :class:`~neighbayes.models.SEMProbit`
and their SDEMs share, on the NumPy and JAX (:mod:`._jax`) backends.  The
logit's Kolmogorov scales come from ``augax`` on JAX and from
:mod:`neighbayes.samplers._utils._kolmogorov` on NumPy.
"""

from .._registry import register
from ._core import BinaryChain

__all__ = ["BinaryChain"]


register(
    "binary",
    "cross_section",
    backends={"numpy", "jax"},
    options={"slice_width"},
)

# The panel: the sweep on I_T ⊗ W with the panel's unit and period effects,
# random or spatially correlated, on both backends.
register(
    "binary",
    "panel",
    backends={"numpy", "jax"},
    options={"slice_width"},
)
