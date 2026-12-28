# Gaussian models

Each class is one spatial process. The same class fits a cross-section or a panel.

## Cross-sections

| Class | Equation |
|---|---|
| `OLS` | $y = X\beta + \varepsilon$ |
| `SLX` | $y = X\beta + WX\theta + \varepsilon$ |
| `SAR` | $y = \rho Wy + X\beta + \varepsilon$ |
| `SEM` | $y = X\beta + u, \quad u = \lambda Wu + \varepsilon$ |
| `SDM` | $y = \rho Wy + X\beta + WX\theta + \varepsilon$ |
| `SDEM` | $y = X\beta + WX\theta + u, \quad u = \lambda Wu + \varepsilon$ |

The errors are $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$, or with `robust=True` Student-t with
the degrees of freedom $\nu$ held fixed.

## Panels

A class becomes a panel when it is given time, through `time_col` or `T`. Each equation above then
holds in every period, with $W$ acting within the period, and gains the effects the model asks for:

$$y_t = \rho W y_t + X_t\beta + WX_t\theta + a + \tau_t \mathbf{1} + u_t, \qquad u_t = \lambda W u_t + \varepsilon_t,$$

where each class sets to zero the terms it lacks in a cross-section.

### Fixed effects

`unit_effects="fixed"` adds one free level $a_i$ per unit and `time_effects=True` one level $\tau_t$
per period; both together give the two-way model. The effects are removed by a within
transformation, and the likelihood is the transformed one of Lee and Yu (2010).

### Random effects

`unit_effects="random"`, `"spatial"` and `"double"` draw the unit effects from a distribution whose
standard deviation is estimated:

$$a = \bar X\pi_1 + W\bar X\pi_2 + \zeta, \qquad \zeta = \lambda_a W\zeta + v, \qquad v \sim \mathcal{N}(0, \sigma_a^2 I),$$

where $\bar X$ holds each unit's means of the covariates that vary over time.

| `unit_effects` | $\pi_1$, $\pi_2$ | $\lambda_a$ | The effects are |
|---|---|---|---|
| `"random"` | 0 | 0 | independent |
| `"spatial"` | 0 | estimated | correlated with their neighbors' |
| `"double"` | estimated | estimated | correlated with the covariates and with their neighbors' |

All six classes take them. In the posterior $\zeta$ is `unit_effect`, $\sigma_a$ is `unit_effect_sd`
and $\lambda_a$ is `unit_effect_lam`. The coefficients $\pi_1$ and $\pi_2$ are in `beta`, on columns
named `{x}_mean` and `W_{x}_mean`. Impacts leave those columns out, since they describe the
effects.

The means are the terms of Mundlak (1978) and their lags those of Debarsy (2012), and
`mundlak` adds them beside `"random"` or `"spatial"` effects: `True` the means alone, `"durbin"` the
means and their lags. `"double"` is `unit_effects="spatial"` with `mundlak="durbin"`. Where the model
has $WX$ among its covariates, `mundlak=True` includes the unit means of $WX$ too, which are the lags
of the means.

Random effects that leave out a correlation the data have misstate the estimates. On 200 simulated
SAR panels of 400 units and 5 periods, with $\rho = 0.4$, $\beta = 1$ and effects correlated both
ways:

| `unit_effects` | Mean $\hat\rho$ | 95% intervals that cover $\rho$ | Mean $\hat\beta$ | 95% intervals that cover $\beta$ |
|---|---|---|---|---|
| `"random"` | 0.503 | 2% | 1.124 | 5% |
| `"spatial"` | 0.405 | 96% | 1.128 | 2% |
| `"double"` | 0.398 | 96% | 1.003 | 97% |
| `"fixed"` | 0.398 | 97% | 1.003 | 97% |

Fixed effects allow any correlation with the covariates, but drop the covariates that do not vary
over time. `"double"` keeps those.

`time_effects=True` adds one effect per period, a shift from the first period with a normal prior
(`time_effect`). Inside a spatial lag with a row-standardized $W$ the likelihood carries the
correction described for the [count panels](counts.md#panels).

The prior on $\sigma^2$ is $\text{Inv-}\Gamma(2, s_w^2)$ with $s_w^2$ the variance of $y$ within units, as in
[`Multilevel`](multilevel.md), and the prior on $\sigma_a$ is half-Cauchy with scale $\mathrm{sd}(y)$.

The Gibbs sampler proposes the spatial parameters and the two standard deviations together, with the
unit effects and $\beta$ integrated out, then updates each one given the effects. The second step alone
gives about one effective draw per 100 sweeps when the unit effects are small against
$\sigma/\sqrt{T}$, the common spatial panel of many units and few periods. A sweep reads the data through cross-products and unit
means, so it costs the same whatever the number of periods. NUTS fits `"random"` effects only, and is
what fits them with `robust=True`; `"spatial"` and `"double"` effects take normal errors.

## Dynamic panels

`dynamic=True` adds the outcome's time lag. A dynamic panel takes `time_effects=True` but no unit
effects: demeaning by unit would correlate the demeaned time lag with the demeaned disturbance
(Nickell 1981).

| Class | Equation |
|---|---|
| `OLS` | $y_t = \phi y_{t-1} + X_t\beta + \tau_t\mathbf{1} + \varepsilon_t$ |
| `SLX` | $y_t = \phi y_{t-1} + X_t\beta + WX_t\gamma + \tau_t\mathbf{1} + \varepsilon_t$ |
| `SAR` | $y_t = \phi y_{t-1} + \rho W y_t + X_t\beta + \tau_t\mathbf{1} + \varepsilon_t$ |
| `SEM` | $y_t = \phi y_{t-1} + X_t\beta + \tau_t\mathbf{1} + u_t, \quad u_t = \lambda W u_t + \varepsilon_t$ |
| `SDM` | $y_t = \phi y_{t-1} + \rho W y_t + \theta W y_{t-1} + X_t\beta + WX_t\gamma + \tau_t\mathbf{1} + \varepsilon_t$ |
| `SDM`, `dynamic="restricted"` | the same, with $\theta = -\rho\phi$ |
| `SDEM` | $y_t = \phi y_{t-1} + X_t\beta + WX_t\gamma + \tau_t\mathbf{1} + u_t, \quad u_t = \lambda W u_t + \varepsilon_t$ |

Here $\theta$, `theta` in the posterior, is the coefficient of the space-time lag $Wy_{t-1}$, and
$\gamma$ stands for the coefficients of the Durbin terms.
