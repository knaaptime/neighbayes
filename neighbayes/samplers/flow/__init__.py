r"""Gibbs samplers for the origin–destination flows.

The count flows filter the covariates only,

.. math::

    \log\mu = A(\rho)^{-1} X\beta,

with ``A`` either separable, :math:`L_o \otimes L_d` on ``n × n`` solves, or
unrestricted, with three free spatial parameters (:mod:`._filters`).

* :mod:`._gaussian` — the unrestricted Gaussian flows.
* :mod:`._negbin_separable` / :mod:`._negbin_separable_jax` — the separable NB
  flow, slicing the exact likelihood.
* :mod:`._negbin_unrestricted_jax` — the unrestricted NB flow on JAX; on NumPy it
  is the chain of :mod:`..polya_gamma._negbin`.
* :mod:`._poisson` — the Poisson flows, by an auxiliary mixture
  (:mod:`._poisson_augment`, :mod:`._poisson_mixture`).
* :mod:`._zinb` / :mod:`._zinb_jax` and :mod:`._hurdle` / :mod:`._hurdle_jax` — the
  separable ZINB and hurdle flows, two equations each.
* :mod:`._equation` / :mod:`._equation_jax` — one separable equation under
  Pólya–Gamma weights.
* :mod:`._design` — the rank-one structure of a flow design.
"""
