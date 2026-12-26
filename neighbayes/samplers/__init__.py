"""Custom Gibbs samplers for spatial econometric models.

The spatial families each have a subpackage: :mod:`.gaussian`, :mod:`.binary`
(logit and probit), :mod:`.negbin` and :mod:`.two_part` (hurdle and zero-inflated
NB), with :mod:`.multilevel` and :mod:`.panel` for the multilevel and
random-effects Gaussian models.  :mod:`.flow` holds the flows' samplers and
:mod:`.polya_gamma` the aspatial count panels'.  :mod:`._utils` holds what they
share: the chain loops of each backend (``_sweeps``, ``_jax_utils``), slice
sampling, progress bars and the assembly of a ``DataTree``.

This module re-exports nothing: a family registers its Gibbs sampler
(:mod:`._registry`) when its own module is imported, and every model module
imports the family it needs, which keeps ``neighbayes.models`` quick to import.
"""
