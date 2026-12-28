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

`unit_effects="random"` draws the unit effects from a common distribution,
$a_i \sim \mathcal{N}(0, \sigma_\alpha^2)$. `OLS`, `SAR`, `SEM` and `SDEM` take it, without time
effects.

The Gibbs sampler updates $\sigma_\alpha$ by interweaving a centered step
($\sigma_\alpha \mid \alpha$) with a non-centered one ($\sigma_\alpha \mid \alpha/\sigma_\alpha$,
exact under the Gaussian likelihood). The centered step alone mixes at about 1% of draws when the
unit effects are small against $\sigma/\sqrt{T}$, the common spatial panel of many units and few
periods.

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
