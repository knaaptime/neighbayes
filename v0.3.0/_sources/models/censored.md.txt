# Censored outcomes

A Tobit observes a latent outcome $y^*$ from the threshold $c$ upward (`censoring`, zero by
default): $y_i = \max(c, y_i^*)$. The spatial process is on $y^*$.

| Class | Equation |
|---|---|
| `SARTobit` | $y^* = \rho W y^* + X\beta + \varepsilon$ |
| `SEMTobit` | $y^* = X\beta + u, \quad u = \lambda Wu + \varepsilon$ |
| `SDMTobit` | $y^* = \rho W y^* + X\beta + WX\theta + \varepsilon$ |

The errors are $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$, or Student-t with `robust=True`. The
models sample by NUTS, which draws each censored unit's $y_i^*$ below $c$.

## Impacts

`impacts()` reports effects on the latent outcome $y^*$, so censoring does not attenuate them:
the effect on the observed $y$ is smaller wherever a unit can fall below $c$.

## Panels

`SARTobit` and `SEMTobit` take a panel through `time_col`, or `N` and `T`, with the process
within each period. The panel takes no unit or time effects, because a within transformation
would mix censored and uncensored values in the likelihood.
