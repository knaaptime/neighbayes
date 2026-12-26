r"""Flow samplers for a negative binomial whose filter has no disturbance.

.. math::

    y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \qquad
    \mu = \exp\{A(\rho)^{-1} X\beta\}

The multiplier propagates the covariates only, and the dispersion :math:`\alpha`
carries the counts' own noise.

* :mod:`._flow_exact` / :mod:`._flow_exact_jax` — the separable flow, slicing the
  exact likelihood.
* :mod:`._flow_jax` — the unrestricted flow on JAX; on NumPy it is the chain of
  :mod:`..count_panel`.
* :mod:`._flow_structured_fe` / :mod:`._flow_structured_fe_jax` — one separable
  equation under Pólya–Gamma weights, two of which make the ZINB and hurdle flows.
* :mod:`._flow_structured` — the rank-one structure of a flow design.
"""
