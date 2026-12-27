# Binary outcomes

A binary outcome is the sign of a latent utility, $y_i = \mathbf{1}[y_i^* > 0]$, and the spatial
process is on $y^*$. The disturbance $\varepsilon$ is standard logistic for the logits and standard
normal for the probits, so the link fixes its scale and there is no variance to estimate.

| Class | Equation |
|---|---|
| `Logit`, `Probit` | $y^* = X\beta + \varepsilon$ |
| `SARLogit`, `SARProbit` | $y^* = (I - \rho W)^{-1}(X\beta + \varepsilon)$ |
| `SEMLogit`, `SEMProbit` | $y^* = X\beta + (I - \lambda W)^{-1}\varepsilon$ |
| `SDEMLogit`, `SDEMProbit` | $y^* = X\beta + WX\theta + (I - \lambda W)^{-1}\varepsilon$ |

The multiplier carries the disturbance as well as the covariates, as in the Gaussian SAR, and each
spatial model becomes its aspatial one when $\rho$ or $\lambda$ is zero. `SARProbit` is the SAR
probit of McMillen (1992) and LeSage and Pace (2009, §10.1). `SDEMLogit` and `SDEMProbit` give the
covariates' spillover its own coefficients $\theta$ and the clustering of the disturbance its own
$\lambda$, which a SAR ties together through one $\rho$.

Binary outcomes say little about $\rho$: expect to need about 900 units or more.

## Impacts

Impacts are on the latent utility by default (`scale="logodds"` for the logits, `"index"` for the
probits). `impacts(scale="probability")` gives them on $P(y_i = 1) = P(u_i > -m_i)$, with
$u = S(\rho)\varepsilon$, $m = S(\rho)X\beta$ and $S(\rho) = (I - \rho W)^{-1}$:

$$\frac{\partial P(y_i = 1)}{\partial x_{jk}} = f_{u_i}(-m_i)\,S_{ij}\beta_k.$$

For the probit $f_{u_i}$ is a normal density (LeSage and Pace 2009). For the logit it is the
density of a weighted sum of logistics, estimated at each posterior draw by Monte Carlo,
conditioning on every disturbance but the unit's own, whose logistic density then enters exactly.
An SEM's covariates have no indirect impact, and an SDEM's indirect impact is $\theta$ times the
mean row sum of $W$.

## Sampling

The spatial models share one exact Gibbs sweep:

1. the utilities, from their truncated normal conditionals (Albert and Chib 1993), one at a time
   on NumPy, or on JAX a color class at a time (utilities that share no row of $I - \rho W$ are
   conditionally independent);
2. for the logits, the Kolmogorov scales that make the logistic a normal scale mixture (Holmes and
   Held 2006);
3. $\rho$ or $\lambda$, with $\beta$ integrated out;
4. $\beta$;
5. a scale move that rescales the utilities and $\beta$ together (Liu and Wu 1999), which keeps
   $\rho$ mixing as it nears one (at $\rho = 0.97$ it quadruples its effective draws).

The likelihood is an orthant probability, so these models have no NUTS path. `Logit` and `Probit`
sample by NUTS. With `idata_kwargs={"log_likelihood": True}` the pointwise log-likelihood
integrates each observation's utility out, given the others', for LOO.

## Panels

`SARLogit` and `SARProbit` take a panel through `time_col`, or `N` and `T`:

$$y_t^* = (I - \rho W)^{-1}(X_t\beta + c + \tau_t\mathbf{1} + \varepsilon_t), \quad c = \bar X\pi_1 + W\bar X\pi_2 + \zeta.$$

The unit effects $c$ sit inside the multiplier with the covariates and each period's disturbance.

- `unit_effects="random"` draws them independently, $\zeta \sim \mathcal{N}(\mu, \sigma^2 I)$.
- `unit_effects="spatial"` gives them a SAR of their own,
  $\zeta - \mu = \lambda W(\zeta - \mu) + u$, $u \sim \mathcal{N}(0, \sigma^2 I)$
  (`unit_effect_lam` and `unit_effect_sd` in the posterior).
- `mundlak=True` adds the unit means of the time-varying covariates ($\bar X\pi_1$, columns
  `{x}_mean`), and `mundlak="durbin"` their spatial lag as well ($W\bar X\pi_2$, columns
  `W_{x}_mean`), so that the effects may follow the covariates of the unit and of its neighbors.
  Impacts leave these columns out.
- `time_effects=True` adds the period effects $\tau_t$.

Random effects whose spatial pattern the Mundlak terms do not absorb misstate $\rho$. With both
`mundlak="durbin"` and `unit_effects="spatial"`, the specification covers effects that follow the
covariates and effects correlated across space.

The sweep is the cross-section's on $I_T \otimes W$, with the log-determinant counted $T$ times,
plus the effects. Given the utilities and $\beta$, $c$ is Gaussian with sparse precision
$D'PD + B'B/\sigma^2$, $B = I - \lambda W$, drawn with one sparse Cholesky factorization per sweep
(CHOLMOD on NumPy, `sparsax` on JAX). Then $\lambda$ is drawn by a slice on
$\log|B| - \lVert B(c - \mu)\rVert^2 / 2\sigma^2$, and $\sigma$ under its half-$t$ prior.

## Random effects in a cross-section

A cross-section with one observation per unit takes no unit effects. Their standard deviation
trades off against $\beta$ (the logit's attenuation) and against $\rho$ or $\lambda$, and binary
outcomes barely constrain the trade: on 1,225 units with effects of standard deviation 2, an SEM
logit with such effects put $\lambda$ near 0.3 where the truth was 0.5, and the effects' standard
deviation at 6 ± 6, held only by its prior.

`SEMProbit` takes `unit_effects="random"` when each unit, a row of $W$, is observed more than once.
`unit_col`, or `units` with arrays, gives each observation's unit:

$$y_j = \mathbf{1}[x_j'\beta + c_{u(j)} + \varepsilon_j > 0], \quad c = \lambda W c + v, \quad v \sim \mathcal{N}(0, \sigma_c^2 I), \quad \varepsilon \sim \mathcal{N}(0, I).$$

The error process is then on the effects (`unit_effect`, with standard deviation
`unit_effect_sd`) and the disturbance stays with its observation. This is the probit with spatially
structured effects of Smith and LeSage (2004; LeSage and Pace 2009, §10.6). It samples by NUTS, and
its probability impacts are average marginal effects with no indirect part.
