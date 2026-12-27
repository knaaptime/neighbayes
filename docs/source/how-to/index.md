# User guide

## Models by outcome

| Outcome | Guide |
|---|---|
| Yes or no | [Binary outcomes](spatial_logit.ipynb) |
| Counts | [Counts](negbin_estimation.ipynb) |
| Counts with many zeros | [Excess zeros](zinb_estimation.ipynb) |
| Observed only above or below a threshold | [Censored outcomes](tobit_models.ipynb) |
| Flows between units, continuous or logged | [Flows](flow_models.ipynb) |
| Flows between units, as counts | [Flow counts](flow_counts.ipynb) |

The [tutorials](../tutorial/index.md) cover continuous outcomes.

```{toctree}
:hidden:
:maxdepth: 1

Binary outcomes <spatial_logit>
Counts <negbin_estimation>
Excess zeros <zinb_estimation>
Censored outcomes <tobit_models>
Flows <flow_models>
Flow counts <flow_counts>
```

## Choosing a specification

- [Lagrange-multiplier tests](bayesian_lmtests.ipynb) say which spatial terms the data ask for,
  from a fit without them.
- [Cross-validation](spatial_cv_demo.ipynb) compares fitted models by their predictions.

```{toctree}
:hidden:
:maxdepth: 1

Lagrange-multiplier tests <bayesian_lmtests>
Cross-validation <spatial_cv_demo>
```

## Fitting and prediction

- [Priors](priors.ipynb): read the defaults, change them, and test the results' sensitivity to
  them.
- [Samplers](gibbs_sampler.ipynb): choose the sampler and backend, and check convergence.
- [Prediction](prediction.ipynb): predict outcomes at units the model was not fitted to.

```{toctree}
:hidden:
:maxdepth: 1

Priors <priors>
Samplers <gibbs_sampler>
Prediction <prediction>
```
