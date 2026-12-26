"""Gibbs samplers for the SAR hurdle and zero-inflated NB (:mod:`._core`).

Registers ``("hurdle", "cross_section")`` and ``("zinb",
"cross_section")``, which the ``SARHurdleNegBin`` and ``SARZINB``
use, on the NumPy and JAX (:mod:`._jax`) backends.
"""

from .._registry import register
from ._core import make_chain

__all__ = ["make_chain"]


for _likelihood in ("hurdle", "zinb"):
    register(
        _likelihood,
        "cross_section",
        backends={"numpy", "jax"},
        options={"slice_width"},
    )
