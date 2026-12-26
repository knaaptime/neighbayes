"""Custom Gibbs samplers for spatial econometric models.

One subpackage per family (:mod:`.gaussian`, :mod:`.binary_latent`,
:mod:`.negbin_latent`, :mod:`.two_part_latent`, :mod:`.multilevel`,
:mod:`.panel` for the random-effects panels, :mod:`.count_panel` and the flow
samplers in :mod:`.negbin_reduced`, :mod:`.poisson_reduced`, :mod:`.zinb` and
:mod:`.hurdle`), and :mod:`._utils` for what they share: the chain loops of
each backend (``_sweeps``, ``_jax_utils``), slice sampling, progress bars and
the assembly of a ``DataTree``.

This module re-exports nothing: a family registers its Gibbs sampler
(:mod:`._registry`) when its own module is imported, and every model module
imports the family it needs, which keeps ``neighbayes.models`` quick to import.
"""
