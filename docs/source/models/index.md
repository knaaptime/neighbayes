# Models

A model class names a **process** (aspatial, SLX, SAR, SEM, SDM, SDEM) and a **family**
(Gaussian, Tobit, logit, probit, and the count families), plus `Flow` when the outcome is an
origin–destination flow: `SAR`, `SARLogit`, `SARNegBinFlow`. The panel structure, the effects and
the dynamics are arguments of the class. A combination the package does not implement raises when
the model is constructed.

## Classes

| Outcome | Classes | As a panel |
|---|---|---|
| [Continuous](gaussian.md) | `OLS`, `SLX`, `SAR`, `SEM`, `SDM`, `SDEM` | all, with fixed, random, spatial or doubly correlated unit effects, time effects, or a lagged outcome |
| [Continuous, in nested groups](multilevel.md) | `Multilevel` | no |
| [Binary](binary.md) | `Logit`, `SARLogit`, `SEMLogit`, `SDEMLogit`, `Probit`, `SARProbit`, `SEMProbit`, `SDEMProbit` | `SARLogit`, `SARProbit`, `SEMLogit` and `SEMProbit`, with random, spatial or doubly correlated unit effects and time effects |
| [Censored](censored.md) | `SARTobit`, `SEMTobit`, `SDMTobit` | `SARTobit` and `SEMTobit`, without effects |
| [Counts](counts.md) | `NegBin`, `SARNegBin`, `SEMNegBin`, `SDEMNegBin` | `NegBin` and `SARNegBin`, with random unit effects and time effects |
| [Counts with excess zeros](counts.md) | `SARZINB`, `SARHurdleNegBin` | both, with random unit effects and time effects; `ZINB` and `HurdleNegBin` are panels only |
| [Flows](flows.md) | `OLSFlow`, `SARFlow`, `SEMFlow` | all, with fixed pair effects and time effects |
| [Flow counts](flows.md) | `NegBinFlow`, `SARNegBinFlow`, `SARPoissonFlow`, `SARZINBFlow`, `SARHurdleNegBinFlow` | all but `SARPoissonFlow` |

## Design arguments

| Argument | Effect |
|---|---|
| `time_col` (with a formula) or `N` and `T` (with arrays) | makes the model a panel; a flow takes `T` alone |
| `unit_effects`, or `pair_effects` for a flow | `None`, `"fixed"` or `"random"`; the Gaussian and the binary SAR panels also take `"spatial"` and `"double"` |
| `mundlak` | `True` adds the covariates' unit means beside random unit effects; `"durbin"` adds the means' spatial lags as well |
| `time_effects=True` | adds one effect per period |
| `dynamic=True` | adds the outcome's time lag; `"restricted"` gives the restricted dynamic SDM |
| `separable=True` | pins $\rho_w = -\rho_d \rho_o$ in a flow model |
| `robust=True` | gives a Gaussian or Tobit model Student-t errors with fixed degrees of freedom |

A formula puts a constant in the design unless it says `0 +` or `- 1`, and an array or DataFrame `X`
without a constant gets one too. Every spatial model needs it: under a row-standardized $W$ the
constant is its own spatial lag, so without it $\rho$ or $\lambda$ takes up the outcome's level.

Panel arrays are stacked by period, then unit, in the order of the rows of $W$ within each period.
