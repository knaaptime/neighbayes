"""Gibbs samplers for the latent SAR hurdle and zero-inflated NB (:mod:`._core`).

Registers ``("hurdle_latent", "cross_section")`` and ``("zinb_latent",
"cross_section")``, which the latent ``SARHurdleNegBin`` and ``SARZINB``
use, on the NumPy and JAX (:mod:`._jax`) backends.
"""

from .._registry import register
from ._core import make_chain

__all__ = ["make_chain"]


for _likelihood in ("hurdle_latent", "zinb_latent"):
    register(
        _likelihood,
        "cross_section",
        backends={"numpy", "jax"},
        options={"slice_width"},
    )
