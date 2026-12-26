"""Gibbs samplers for the hurdle NB models: the aspatial panel and the SAR flows.

A hurdle splits each count into a binary half, a logit on ``d = 1(y > 0)``, and
a positive half, a zero-truncated NB2 on the cells with ``y > 0``.  With
unlinked halves the likelihood factorizes; the samplers draw both halves in one
sweep.

* :mod:`._core` — the chain, which sweeps the two halves' equations.
* :mod:`._panel` — its equations for the aspatial panel.
* :mod:`._flow_structured` / :mod:`._flow_structured_jax` — those of the separable
  flow, on ``n × n`` solves, and the same sampler on JAX.
* :mod:`._truncated` / :mod:`._truncated_jax` — the zero-truncated NB2 pieces.
"""
