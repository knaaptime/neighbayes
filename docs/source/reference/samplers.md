# Samplers and backends

## Choosing a sampler

`fit()` runs Gibbs whenever the model has a Gibbs sampler and NUTS otherwise.
`sampler="gibbs"` or `sampler="nuts"` chooses one.

| Models | Gibbs | NUTS |
|---|---|---|
| `SAR`, `SEM`, `SDM`, `SDEM`, cross-section or static panel | default | yes |
| the same, with `robust=True` | default, but not with random effects | yes |
| any Gaussian panel with random unit effects | default | yes, but not with spatial or doubly correlated ones |
| dynamic panels | no | yes |
| `Multilevel` | default | yes |
| `OLS`, `SLX` without random effects, the Tobits, `Logit`, `Probit` | no | yes |
| the SAR, SEM and SDEM logits, probits and negative binomials, `SARZINB`, `SARHurdleNegBin` | default | no |
| `SEMProbit` with spatial effects | no | yes |
| `NegBin` | default as a panel, no in a cross-section | yes |
| `ZINB`, `HurdleNegBin` | default | yes |
| `SARFlow`, `SEMFlow` | default, but not with `separable=True` or `robust=True` | yes |
| `OLSFlow` | no | yes |
| `NegBinFlow`, `SARNegBinFlow`, `SARZINBFlow`, `SARHurdleNegBinFlow` | default | yes, but not with fixed effects |
| `SARPoissonFlow` | default | no |

Asking for a sampler the model lacks raises. `target_accept` belongs to NUTS and raises with Gibbs.
NUTS needs the `nuts` extra ([installation](../installation.md)).

## Backends

For a Gibbs sampler, `backend` selects what executes it:

| Value | Behavior |
|---|---|
| `"auto"` | the default: JAX when it is installed and the model has a JAX sampler, else NumPy |
| `"jax"` | the sweep compiled into one XLA program; chains run in parallel, one thread each |
| `"numpy"` | NumPy and SciPy; chains as separate processes through `joblib`, controlled by `n_jobs` |

Both run the same sampler on the same posterior. For NUTS, `backend` names the implementation:
`"pymc"` (the default), `"nutpie"`, `"numpyro"` or `"blackjax"`. A backend that belongs to the
other sampler raises.

These Gibbs samplers run on NumPy only: the aspatial count panels
(`NegBin`, `ZINB`, `HurdleNegBin`), `NegBinFlow`, `SARPoissonFlow`, the unrestricted `SARFlow` and
`SEMFlow`, and the unrestricted `SARNegBinFlow` as a panel.

On Apple silicon `"pymc"` spawns a process for each chain, as PyMC does from
6.5, and each one imports your script. A script therefore needs its `fit()`
calls under `if __name__ == "__main__":`, or `cores=1`. A notebook needs
neither.

A JAX sweep is compiled once per model structure (its dimensions and its
process, effect and prior options) and reused for the rest of the session. The
first fit pays for compilation, from under a second to a few seconds; a refit,
a longer run, or new data of the same dimensions on the same graph does not, so
a simulation study compiles once rather than once per replicate.

## Gaussian models

`SAR`, `SEM`, `SDM` and `SDEM`, in a cross-section or a panel with fixed effects, share one partially
collapsed Gibbs sweep (van Dyk and Park 2008):

| Block | Conditional | Update |
|---|---|---|
| σ² given β, ρ, y | inverse gamma | direct draw |
| ρ (or λ) given σ², y | one-dimensional, β integrated out | adaptive slice |
| β given ρ, σ², y | normal | direct draw |

Integrating β out of the ρ step removes their correlation, and β is redrawn straight after it, so
each kept draw is one from the joint posterior. For a lag the density of ρ is the log-determinant plus
a quadratic whose coefficients are computed once per sweep. For an error process each evaluation also
factors a $k \times k$ matrix. With `robust=True` the sweep first draws the scales that make the
Student-t errors a normal mixture (Geweke 1993). `slice_width` sets the initial slice interval.

Panels with random unit effects have a sampler of their own, which also [updates the spatial parameters
and the standard deviations together](../models/gaussian.md#random-effects), the effects and β
integrated out. It serves `OLS` and `SLX` too.

## Panels of `NegBin`

| Block | Conditional | Update |
|---|---|---|
| ω given β, α, y | Pólya–Gamma | direct draw |
| β given ω, y | normal, the unit effects integrated out | direct draw |
| unit effects given β, ω, y | normal | direct draw |
| α given y, η | one-dimensional | slice on log α |

The samplers of the other families are described with their models: [multilevel](../models/multilevel.md),
[binary](../models/binary.md), [counts](../models/counts.md) and [flows](../models/flows.md).
