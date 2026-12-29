# Specification tests

The Lagrange-multiplier tests choose a spatial specification. They are called directly
from `neighbayes.diagnostics.lmtests` or through `spatial_diagnostics()` and
`spatial_diagnostics_decision()` on any fitted model.

The tests and their nulls are those of Knaap (2026), whose OLS decision tree the
specification search extends.
The construction differs from the paper's in three ways. The score at each draw is
orthogonalized to the parameters the null estimates, where the paper uses the
raw score. The reported statistic is the test at the posterior-mean
parameters, where the paper reports the posterior mean of the per-draw
statistic. And the score's mean and variance allow for the estimated coefficients.

## Gaussian models

Each Gaussian test is the score test of the general nesting model,
$(I - \rho W)y = X\beta + WX\theta + u$, $(I - \lambda W)u = \varepsilon$, at the
fitted null. The score of the tested parameters is evaluated at every posterior
draw, Neyman-orthogonal to everything the null estimates (Doğan, Taşpınar &
Bera 2021),

$$g^*_T = g_T - J_{TF}J_{FF}^{-1}g_F,$$

with the efficient information $J_{TT} - J_{TF}J_{FF}^{-1}J_{FT}$ at the
posterior mean. At a draw the scores $g_F$ of the null's own parameters are not
zero, as they are at the restricted maximum, so a raw score correlated with them
would carry their posterior spread: the lag score does, through the part of
$WX\beta$ in the span of $X$ (for a row-standardized $W$, the intercept's
$\beta_0 W\mathbf 1 = \beta_0\mathbf 1$). The reported statistic and p-value are
the test at the posterior-mean parameters, the counterpart of the score test at
the estimate. The per-draw values, and the interval reported from them, show how
far the score moves over the posterior and are not part of the test. A robust
test also removes the directions its alternative leaves at zero (Bera & Yoon
1993), so a test robust only to parameters the null estimates is the plain test.

| Test | $H_0$ | Null | Robust to | df |
|------|-------|------|-----------|----|
| LM-Lag | $\rho = 0$ | OLS, SLX, SEM | | 1 |
| LM-Error | $\lambda = 0$ | OLS, SLX, SAR | | 1 |
| LM-SDM (joint) | $\rho = \theta = 0$ | OLS | | $1 + k_{wx}$ |
| LM-SLX-Error (joint) | $\lambda = \theta = 0$ | OLS | | $1 + k_{wx}$ |
| Robust LM-Lag | $\rho = 0$ | OLS | $\lambda$ | 1 |
| Robust LM-Error | $\lambda = 0$ | OLS | $\rho$ | 1 |
| Robust LM-Lag-SDM | $\rho = 0$ | SLX | $\lambda$ | 1 |
| Robust LM-Error-SDEM | $\lambda = 0$ | SLX | $\rho$ | 1 |
| LM-WX | $\theta = 0$ | OLS, SAR, SEM | | $k_{wx}$ |
| Robust LM-WX | $\theta = 0$ | OLS | $\rho$ | $k_{wx}$ |
| Robust LM-WX | $\theta = 0$ | SAR | $\lambda$ | $k_{wx}$ |
| Robust LM-Error | $\lambda = 0$ | SAR | $\theta$ | 1 |
| Robust LM-Lag | $\rho = 0$ | SEM | $\theta$ | 1 |
| Robust LM-WX | $\theta = 0$ | SEM | $\rho$ | $k_{wx}$ |
| LM-Error-SDM | $\lambda = 0$ | SDM | | 1 |
| LM-Lag-SDEM | $\rho = 0$ | SDEM | | 1 |

At a degenerate posterior on the OLS estimate, and without the correction below, the
tests are the classical ones: Anselin et al. (1996)'s LM-lag, LM-error and their
robust pair, and the WX and joint tests of Koley & Bera (2024).

### Many covariates

The classical lag and error tests take the coefficients as known. Estimating them
projects the errors off the columns of $X$, and the score $e^\top We/\sigma^2$ then has
mean $\mathrm{tr}(MW)$ and not $\mathrm{tr}\,W = 0$, with $M = I - X(X^\top X)^{-1}X^\top$.
The difference is small for a few covariates and grows with their number. With a
dummy for each block of 25 units, the classical 5% LM-Error rejects a correct OLS in 13%
of datasets at 400 units and 63% at 2,500. A larger sample makes it worse, because it
has more blocks.

The Gaussian tests here take the score's mean and variance at the estimated
coefficients (McCullagh & Tibshirani 1990). At the OLS null that replaces
$\mathrm{tr}\,W$ by $\mathrm{tr}(MW)$ and $\mathrm{tr}(W^\top W + W^2)$ by
$\mathrm{tr}(MW^\top MW + MWMW)$, and at the other nulls $M$ projects in the metric of
the fitted error covariance. For $\lambda$ and the variances the result is the score of
the restricted likelihood. The tests then reject a correct OLS, SAR or SEM with
those dummies in 4 to 7% of datasets, test by test. With a few covariates they are
close to `spreg`'s LM tests, and with many they are not.

For the error test the correction goes back to Moran's $I$. Cliff & Ord (1972) derived
the mean and variance of $I = e^\top We/e^\top e$ on regression residuals (for a
row-standardized $W$), Rahman & King (1997) derived score tests of the disturbances
from the marginal likelihood, and Baltagi & Yang (2013) centered and rescaled LM-Error
in a linear regression and in panels with random or fixed effects. At the OLS null, with
$\sigma^2 = e^\top e/(n-k)$, the corrected LM-Error is

$$\mathrm{LM}_\lambda = \frac{n-k}{n-k+2}\,z_I^2,$$

where $z_I$ is Moran's $I$ less its mean, over its standard deviation. The tests here
divide by the posterior mean of $\sigma^2$, which moves the statistic slightly. The
Moran's $I$ that `spreg` reports for regression residuals therefore keeps its size with
many dummies where its LM-Error does not: in one set of 2,000 datasets with 2,500 units
and 100 blocks they reject a correct OLS in 4.6% and 67%.

The correction does not reach the logit, probit and negative binomial tests below.

### The test's estimate

Every test carries an estimate of the coefficients it tests (Knaap 2026b),

$$\tilde\psi = V^{-1}g^*_T, \qquad V = J_{TT} - J_{TF}J_{FF}^{-1}J_{FT},$$

with covariance $V^{-1}$. The statistic is the estimate's squared distance from
zero, $\tilde\psi^\top V\tilde\psi$, which for one coefficient is
$(\tilde\psi/\mathrm{sd})^2$. The table shows it as `estimate` and `estimate_sd`.
A test of several coefficients has one estimate for each, in its
`BayesianLMTestResult`.

The estimate is one step from the fitted model toward the model that adds the
coefficient. For $WX$ the step reaches that model's fit, and for a lag or an error
it overshoots strong dependence: from the OLS fit a $\rho$ of 0.6 comes out near
0.7. A plain test's estimate takes the other terms to be absent, and absorbs them
when they are not. A robust test's estimate leaves the terms it is robust to
free, so the robust lag and error estimates are the two coordinates of one step
toward a model with both.

### Panels

The same tests serve the panels: pooled panels stack their periods, fixed
effects use the transformed likelihood of Lee & Yu (2010) that the demeaned
data give (traces counted $T - 1$ times under unit effects, the direction
$\mathbf 1$ removed under time effects), random, spatial and doubly correlated
unit effects are integrated out of the likelihood (Baltagi, Song & Koh 2003), and
a dynamic panel conditions on its first period with the lagged outcome as a
regressor; the functions carry the `bayesian_panel_lm_*` prefix.

Integrating the effects out leaves two independent samples: the demeaned data,
$T - 1$ periods with the disturbances of a panel without effects, and $\sqrt T$ times
the unit means, whose disturbances have covariance

$$\sigma^2(B^\top B)^{-1} + T\sigma_a^2(C^\top C)^{-1}, \qquad B = I - \lambda W,
\quad C = I - \lambda_a W,$$

with $\lambda_a = 0$ for `"random"` effects. The scores and the information of the
two add. $\sigma_a$ and $\lambda_a$ are parameters the null estimates, the unit
means that `"double"` and `mundlak` add are columns of $X$, and so are the period
dummies of time effects.

The tests take the fitted unit effects as given, so effects that leave out a
correlation the data have look like spatial dependence in the outcome. On 1,000
simulated OLS panels of 225 units and 4 periods, whose effects follow the covariates
and their neighbors, the 5% lag test finds a lag that is not there in 92% of them
under `"random"` effects, 7% under `"spatial"` and 6% under `"double"`.

### Relations among the tests

At the OLS null the lag score is the error score plus $\hat\beta^\top$ times
the WX score, and the error and WX scores are uncorrelated. So the two joint tests
are one statistic, which splits two ways: LM-SDM-Joint = LM-Lag + Robust LM-WX
(Koley & Bera 2024) = LM-Error + LM-WX. The lag robust to WX, their Robust
LM-Lag-SDM, is therefore LM-Error there, and the error and WX tests robust to
each other are the plain ones; the OLS suite runs none of these duplicates.

### Specification search

`spatial_diagnostics_decision()` names the model to fit next. It asks two
things of each term a fitted model leaves out: whether it is there, and whether it
is large enough to matter. `negligible` is the largest $\rho$ or $\lambda$ you would
ignore. It is 0.1 by default, a convention like $\alpha = 0.05$: under a
row-standardized $W$, a lag of that size adds 11% to a covariate's total impact. Set
it when your question calls for another limit. With its 95% posterior interval, a term
is

| Verdict | Test | Interval |
|---|---|---|
| present | rejects | not inside $(-d, d)$ |
| negligible | either | inside $(-d, d)$ |
| undetermined | does not reject | reaches beyond $(-d, d)$ |

with $d$ the value of `negligible`. Significance alone would add a negligible term in
a large sample and drop an undetermined one in a small sample. `negligible=0` gives
that search.

The width of the interval comes from the sample. On a rook lattice the LM-Error
interval is the estimate ± 0.13 at 400 units and ± 0.05 at 2,500, so with 400 units
no error process can be shown to be smaller than 0.1.

A covariate's lag has the units of its covariate, so the search measures it by the
$\rho$ that would move the mean as much,
$\theta_k\,\mathrm{sd}(WX_k)/\mathrm{sd}(WX\hat\beta)$. A test of several
coefficients calls them negligible only when each one is.

The verdicts are read by the rule of Anselin et al. (1996), the one `spreg`'s
`stge_classic` implements, with "present" in place of "significant". A plain test
is valid when the other terms are absent and a robust one either way, at a cost in
power, so the robust pair settles only two plain tests that both find their term:

1. No term is present: keep the model.
2. One is: add it.
3. Two are: add the one its robust test still finds. If a lag and an error both
   are, fit the SDM; otherwise the smaller robust p-value decides.

| Fitted | Term present | Next |
|---|---|---|
| OLS | lag; error; WX | SAR; SEM; SLX |
| OLS | lag and error; error and WX | SDM; SDEM |
| SAR | WX or error | SDM |
| SEM | lag; WX | SDM; SDEM |
| SLX | lag; error | SDM; SDEM |
| SDEM | lag | SDM |

At the OLS fit the lag and the error go to their robust pair whether or not WX is
also present, and the SAR or SEM fit then tests WX. The lag and WX go to Koley &
Bera's robust pair, whose lag test is LM-Error there. That test has not found its
term, so WX goes ahead if Robust LM-WX finds it, and otherwise the smaller p-value
of the two decides. Panel models follow the same trees.

A robust test is exact only near its null, and a strong error process can pass for
a lag beside it. In simulated data from an SEM with $\lambda = 0.8$ the search ends at
the SDM in about one dataset in six. The SDM nests the SEM and the SAR, so it is
still a correct model there, with more coefficients than it needs.

`format="table"` gives every size, interval and verdict, and the trees list the terms
the recommended model leaves out that are not negligible.

### The Durbin models

No model in neighbayes has both a lag and an error process, so data that need both
go to the SDM. It has the error's $WX$ terms, and its one $\rho$ takes up some of
$\lambda$, so it overstates the indirect impacts. In simulated data with
$\rho = \lambda = 0.3$ and 2,500 units, the SDM's indirect impact is about 40% too large,
the SAR's twice the truth and the SDEM's about 30% too small. The direct impacts are
within 1% in both Durbin models. The SDM's own LM-Error-SDM test reports what is
left.

The search does not choose between the SDM and the SDEM, since neither nests the
other. Data from an SDEM with strong $WX$ terms lead from OLS to the SDM, because at
the OLS fit $WX\theta$ looks like a lag. Fit both and compare them with
`bayes_factor_compare_models`. At a few hundred units the data often cannot tell
them apart, and then the two indirect impacts are the answer to report.

The tests take normal errors and an uncensored outcome. A model fitted with
`robust=True` refuses them: fit it with `robust=False`, whose tests keep their size
when the errors are Student-t. The Tobit models have none.

## Logit, probit and negative binomial

At a fitted `Logit`, `Probit` or `NegBin` the tests are the score tests of
the SAR, $\eta = S(\rho)(X\beta + \varepsilon)$ with $\varepsilon$ the family's own
disturbance. Its score at $\rho = 0$ splits into a spillover term
$s = \tilde e^\top W X\beta$ and an error term $q = \tilde e^\top W h$, with
$\tilde e$ the score residual and $h = E[\varepsilon \mid y]$ the predicted
disturbance; the two are uncorrelated, and each is standardized by its own
information, using the Fisher weights.

| Test | Statistic | Score test of | df |
|------|-----------|---------------|----|
| LM-Lag | $(s + q)^2 / (I_s + V_q)$ | SAR | 1 |
| LM-Error | $q^2 / V_q$ | SEM, $\eta = X\beta + S(\lambda)\varepsilon$ | 1 |
| Robust LM-Lag | $s^2 / I_s$ | spillover alone, $\eta = S(\rho)X\beta + \varepsilon$ | 1 |
| Robust LM-Error | $(I_s q - V_q s)^2 / ((I_s + V_q) I_s V_q)$ | error beyond one $\rho$ | 1 |
| LM-SARMA | $s^2/I_s + q^2/V_q$ | both | 2 |

The suites also carry LM-WX and Moran-Working, a Moran diagnostic on the
working residuals that is not the score test of a fitted model. A fitted
spatial model has no suite: the tests with a SAR or SEM as their null
are not derived.

`spatial_diagnostics_decision()` on a `Logit`, `Probit` or `NegBin` gives each test the
same verdict and reads them as a pair (the table names the logit's classes; the negative
binomial's are `SARNegBin`, `SEMNegBin` and `SDEMNegBin`). A SAR
moves both terms, in the proportion its one $\rho$ implies; Robust LM-Error
measures the departure from that proportion.

| Robust LM-Lag | LM-Error | Robust LM-Error | Recommendation |
|---|---|---|---|
| present | — | not | `SARLogit` |
| present | — | present | `SDEMLogit` |
| not | present | present | `SEMLogit` |
| not | present | not | `SEMLogit` or `SARLogit` |
| not | not | — | `Logit` |

A spillover that moves without its share of the error term leads to the SDEM,
which gives each its own parameter; its $\lambda$ near zero then says the
disturbance does not propagate. The next-to-last row is ambiguous by
construction: without a spillover term to compare it against, an error term
alone cannot say whether one $\rho$ moved it.

The GLM scores are orthogonalized and the statistic taken at the
posterior-mean parameters as for the Gaussian tests.

## Origin–destination flows

The flow tests are the score tests of the model
$y = \sum_k \rho_k W_k y + X\beta + u$, $u = \sum_k \lambda_k W_k u + \varepsilon$
at a fitted `OLSFlow`, cross-section or panel (the panel on the Lee and Yu
transformed likelihood). The lags $k$ are the destination's,
$W_d = I_n \otimes W$, the origin's, $W_o = W \otimes I_n$, and the network's,
$W_w = W \otimes W$; the $n^2$ pairs never form a Kronecker product.

A flow model often has a dummy per origin and per destination, and then the
number of coefficients grows with $n$. The score at estimated coefficients has
mean $\mathrm{tr}(MW_k) - \mathrm{tr}(W_k)$ under H₀, where $M$ projects off the
columns of $X$, and its variance falls by a like amount. The tests take the mean
and variance at the estimate (McCullagh & Tibshirani 1990); without them a 5%
test of the destination lag rejects a correct `OLSFlow` with dummies in about
24% of datasets.

| Test | H₀ | df |
|---|---|---|
| LM-Flow-Destination, -Origin, -OD | one of $\rho_d$, $\rho_o$, $\rho_w$ is 0 | 1 |
| LM-Flow-Joint | $\rho_d = \rho_o = \rho_w = 0$ | 3 |
| LM-Flow-Separable | $\rho_d = \rho_o = 0$ in the separable model, $\rho_w = -\rho_d\rho_o$ | 2 |
| LM-Flow-Error | $\lambda_d = \lambda_o = \lambda_w = 0$ | 3 |
| Robust-LM-Flow-Destination, -Origin, -OD | one $\rho$ is 0, robust to the other two | 1 |
| Robust-LM-Flow-Joint | $\rho_d = \rho_o = \rho_w = 0$, robust to $\lambda$ | up to 3 |
| Robust-LM-Flow-Error | $\lambda_d = \lambda_o = \lambda_w = 0$, robust to $\rho$ | 3 |

Only $W_kX\beta$ tells a lag of the outcome from a lag of the disturbance. The
robust joint lag test therefore has as many degrees of freedom as there are
directions in which $W_kX\beta$ leaves the columns of $X$. With a dummy per origin
and per destination and no covariate that varies by pair, there are none, and the
test returns NaN with a warning.

The search sets the three lags jointly against the three error lags jointly, each
coefficient judged on its own size: `SARFlow` if only the lags are present, `SEMFlow`
if only the error lags are, `OLSFlow` if neither is. With both it names the one whose
robust test alone finds its term. Often both robust tests do, because each is exact
only near its null, or neither does. The answer is then `SARFlow or SEMFlow`: fit the
two and compare them. In simulated flows among 25 units with
$\rho_d = 0.35$, $\rho_o = 0.25$ and $\rho_w = 0.1$, both robust tests reject in 99% of
datasets, and the likelihood of the fitted models favors the `SARFlow` in all of them.
A fitted `SARFlow` estimates the lags these tests test, so it has no
suite; neither, yet, do the count flows.

## Sources

- Knaap, E. (2026). "A Bayesian Lagrange-multiplier framework for spatial
  cross-section, panel and flow models." *Spatial Economic Analysis*, 1–22.
  <https://doi.org/10.1080/17421772.2026.2747002>
- Knaap, E. (2026b). "Lagrange multipliers and indirect inference: A novel
  estimator for spatial autoregressive models." Working paper.
- Doğan, O., Taşpınar, S., Bera, A.K. (2021). "A Bayesian robust chi-squared
  test for testing simple hypotheses." *Journal of Econometrics*, 222(2),
  933–958.
- Koley, M., Bera, A.K. (2024). "To Use, or Not to Use the Spatial Durbin
  Model? – That Is the Question." *Spatial Economic Analysis*, 19(1), 30–56.
- Bera, A.K., Yoon, M.J. (1993). "Specification testing with locally
  misspecified alternatives." *Econometric Theory*, 9(4), 649–658.
- Anselin, L., Bera, A.K., Florax, R., Yoon, M.J. (1996). "Simple diagnostic
  tests for spatial dependence." *Regional Science and Urban Economics*, 26(1),
  77–104.
- Baltagi, B.H., Song, S.H., Koh, W. (2003). "Testing panel data regression
  models with spatial error correlation." *Journal of Econometrics*, 117(1),
  123–150.
- Cliff, A., Ord, K. (1972). "Testing for spatial autocorrelation among
  regression residuals." *Geographical Analysis*, 4(3), 267–284.
- Rahman, S., King, M.L. (1997). "Marginal-likelihood score-based tests of
  regression disturbances in the presence of nuisance parameters." *Journal of
  Econometrics*, 82(1), 81–106.
- Baltagi, B.H., Yang, Z. (2013). "Standardized LM tests for spatial error
  dependence in linear or panel regressions." *The Econometrics Journal*, 16(1),
  103–134.
- McCullagh, P., Tibshirani, R. (1990). "A simple method for the adjustment of
  profile likelihoods." *Journal of the Royal Statistical Society B*, 52(2),
  325–344.
- LeSage, J.P., Pace, R.K. (2008). "Spatial Econometric Modeling of
  Origin–Destination Flows." *Journal of Regional Science*, 48(5), 941–967.
- Lee, L.-F., Yu, J. (2010). "Estimation of spatial autoregressive panel data
  models with fixed effects." *Journal of Econometrics*, 154(2), 165–185.
