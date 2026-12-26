"""Gibbs samplers for the hurdle NB models: the aspatial panel and the SAR flows.

A hurdle splits each count into a binary half, a logit on ``d = 1(y > 0)``, and
a positive half, a zero-truncated NB2 on the cells with ``y > 0``.  With
unlinked halves the likelihood factorizes; the samplers draw both halves in one
sweep.

* :mod:`._panel` — the aspatial panel, unit and period effects in both halves.
* :mod:`._flow_structured` / :mod:`._flow_structured_jax` — the separable flow
  hurdle on ``n × n`` solves, pair and period effects in both halves.
* :mod:`._truncated` — the zero-truncated NB2 pieces they share.
"""

from .._registry import register


def _run_hurdle_gibbs(
    model,
    *,
    draws,
    tune,
    chains,
    random_seed,
    thin,
    n_jobs,
    progressbar,
    backend,
    log_likelihood=False,
    **options,
):
    """Registry runner for the hurdle models: a thin adapter over ``_fit_gibbs``."""
    return model._fit_gibbs(
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=random_seed,
        thin=thin,
        n_jobs=n_jobs,
        progressbar=progressbar,
        log_likelihood=log_likelihood,
        **options,
    )


register(
    "hurdle",
    "panel",
    run=_run_hurdle_gibbs,
    backends={"numpy"},
    options={"store_effects"},
    skips_log_likelihood=True,
)
