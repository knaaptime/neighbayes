"""Pólya–Gamma Gibbs samplers for counts whose log mean has no disturbance.

Each chain sweeps one equation for its log mean, or two for the two-part models.
The aspatial panels build theirs on materialized designs, with unit and period
effects (:mod:`.._utils._glm_equation`), and the flows on theirs
(:mod:`..flow._equation` for the separable ones).

* :mod:`._negbin` — the negative binomial, and the augmentation the others share.
* :mod:`._zinb` — the zero-inflated negative binomial.
* :mod:`._hurdle` — the hurdle negative binomial: a logit on ``y > 0`` and a
  zero-truncated NB2 on the positive counts, which share no parameter.
* :mod:`._truncated` / :mod:`._truncated_jax` — the zero-truncated NB2 pieces.
"""
