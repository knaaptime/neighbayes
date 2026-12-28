# Validation

| Notebook | Check |
|---|---|
| [Cross-sections against `spreg`](cross_sectional_spreg_comparison.ipynb) | posterior means against maximum likelihood estimates |
| [MATLAB toolkits](faithfulness_neighbayes.ipynb) | four simulated examples from `panel_g`, `sdemo` and `semip_g`, against their true values |
| [Elhorst et al. (2024)](jgsy2024_replication_neighbayes.ipynb) | a published SDM of regional growth, against its Table 1 |
| [Specification tests against `spreg`](lm_tests_spreg_comparison.ipynb) | the Bayesian LM tests against the classical ones |
| [Decision-tree recovery](lm_tests_dgp_recovery.ipynb) | whether the tree recommends the model that generated the data |

```{toctree}
:hidden:
:maxdepth: 1

Cross-sections against spreg <cross_sectional_spreg_comparison>
MATLAB toolkits <faithfulness_neighbayes>
Elhorst et al. (2024) <jgsy2024_replication_neighbayes>
Tests against spreg <lm_tests_spreg_comparison>
Decision-tree recovery <lm_tests_dgp_recovery>
```
