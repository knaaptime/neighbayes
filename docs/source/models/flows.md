# Flows

$n$ units form $N = n^2$ ordered pairs, and a flow model has one observation per pair, stacked into
$y \in \mathbb{R}^N$. A flow can depend on its neighbors in three ways, each with its own weights
matrix built from the $n \times n$ matrix $W$:

| Dependence | Matrix | On flows |
|---|---|---|
| destination, $\rho_d$ | $W_d = I_n \otimes W$ | from the same origin to the destination's neighbors |
| origin, $\rho_o$ | $W_o = W \otimes I_n$ | to the same destination from the origin's neighbors |
| origin–destination, $\rho_w$ | $W_w = W \otimes W$ | from the origin's neighbors to the destination's neighbors |

The filter is $A(\boldsymbol\rho) = I_N - \rho_d W_d - \rho_o W_o - \rho_w W_w$.
`separable=True` pins $\rho_w = -\rho_d\rho_o$, under which
$A = (I_n - \rho_o W) \otimes (I_n - \rho_d W)$ and every computation reduces to $n \times n$
matrices.

## Continuous flows

| Class | Equation |
|---|---|
| `OLSFlow` | $y = X\beta + \varepsilon$ |
| `SARFlow` | $A(\boldsymbol\rho)y = X\beta + \varepsilon$ |
| `SEMFlow` | $y = X\beta + u, \quad A(\boldsymbol\lambda)u = \varepsilon$ |

The unrestricted `SARFlow` and `SEMFlow` sample by Gibbs on NumPy, with a gradient step on the
spatial parameters, or with `sampler="nuts"` by NUTS. The separable forms, `OLSFlow`, and any model
with `robust=True` (Student-t errors, fixed $\nu$) sample by NUTS. By default
(`nonnegative_dependence=True`) the unrestricted filter's prior holds its three parameters at or
above zero.

As a panel (`T`), each equation holds in every period. `pair_effects="fixed"` and
`time_effects=True` are removed by a within transformation, as in the Gaussian panels of units.

## Flow counts

| Class | Counts | Log-mean |
|---|---|---|
| `NegBinFlow` | negative binomial | $\log\boldsymbol\mu = X\beta$ |
| `SARNegBinFlow` | negative binomial | $\log\boldsymbol\mu = A(\boldsymbol\rho)^{-1}X\beta$ |
| `SARPoissonFlow` | Poisson | $\log\boldsymbol\mu = A(\boldsymbol\rho)^{-1}X\beta$ |

The filter acts on the log-mean, which carries no disturbance. The counts are independent given
$\boldsymbol\mu$, so overdispersion stays with its own pair, where in the
[count models of units](counts.md) the multiplier propagates it.

### Pair effects

`SARNegBinFlow(separable=True, pair_effects="fixed")` is the panel with fixed effects: one level
per pair after the filter, under a flat prior,

$$\log\mu_{ij,t} = (A^{-1}X_t\beta)_{ij} + c_{ij} + \tau_t.$$

Under a flat prior a level inside the filter is a reparameterization of one after it. The pair
levels absorb every time-invariant column (the intercept, log distance, the intraunit indicator,
time-invariant attributes), so $\rho$ and $\beta$ are identified by the variation of the
time-varying columns within pairs, which makes the estimates robust to time-invariant confounding.
A pair with no count in any period has no proper posterior and leaves the likelihood.

The posterior integrates each level out rather than profiling it, and the NB2 log-mean is
information-orthogonal to $\alpha$, so $\alpha$ escapes the leading $O(1/T)$ incidental-parameter
bias of the dummy-variable estimator (Lancaster 2002). In simulation at $T = 2$–16 its posterior
mean showed no bias, where random pair levels pulled $\alpha$ low at small $T$.

The SAR NB flow takes no random pair effects: inside the filter they tie $\rho$ to the spatial
pattern of the pair levels, and in simulation moved it by about ten posterior standard deviations.
`NegBinFlow`, `SARZINBFlow` and `SARHurdleNegBinFlow` take `pair_effects="random"`, partially pooled
as the [unit effects of the count panels](counts.md#panels) are.

### Origin and destination effects

`origin_effects` and `destination_effects` (`"random"` or `"fixed"`) add a level per origin and per
destination after the separable filter,

$$\log\mu_{ij} = (A^{-1}X\beta)_{ij} + \gamma_i + \kappa_j.$$

Random levels are $\gamma_i \sim \mathcal{N}(\mu_o, \tau_o^2)$ and
$\kappa_j \sim \mathcal{N}(\mu_d, \tau_d^2)$ with both scales learned; fixed ones are flat. These
are the production-, attraction- or doubly constrained gravity model with balancing factors
(Griffith and Fischer 2016).

For a row-standardized $W$ the filter maps a column constant along each row to one again, so the
levels absorb the intercept and the time-invariant origin (destination) attributes, which are
dropped with a warning. The spatial parameters are then identified only by the remaining columns,
such as distance; with distance alone they can sit near a bound, on any sampler. With origin levels
alone $\rho_d$ is well identified, with destination levels alone $\rho_o$; with both, $\rho$ is
weakly identified.

### Period effects

`time_effects=True` adds period levels $\tau_t$. Beside other effects the first period is the
baseline; alone, every period has one and the intercept is absorbed. The unrestricted
`SARNegBinFlow` panel takes period effects only.

### Poisson

`SARPoissonFlow` has no dispersion parameter and fits a cross-section. It samples by
auxiliary-mixture Gibbs (Frühwirth-Schnatter and Wagner 2006), since the Poisson has no exact
Pólya–Gamma representation. Use it for counts close to Poisson, with `separable=True`: the
unrestricted form's three parameters trade off along a ridge its sampler crosses slowly.

The normal mixture behind the sampler has lighter tails than the error it replaces, so
overdispersion biases the fit toward the large counts. `fit()` reports the Pearson dispersion
(`idata.attrs["pearson_dispersion"]`) and warns above 2. For overdispersed counts use
`SARNegBinFlow`. With `priors={"alpha_fixed": a}`, `a` 10–20 times the typical mean count, it is an
essentially Poisson model on an exact sampler.

## Flow counts with excess zeros

`SARZINBFlow` and `SARHurdleNegBinFlow` have two parts, each a separable flow model with its own
spatial parameters:

$$\eta_z = A(\boldsymbol\rho_z)^{-1}X_z\beta_z, \qquad \log\boldsymbol\mu = A(\boldsymbol\rho)^{-1}X\beta.$$

In `SARZINBFlow`, $\operatorname{logit}^{-1}(\eta_z)$ is the probability that a pair is active, and
$\mu$ is an active pair's mean. In `SARHurdleNegBinFlow` it is the probability of a positive flow,
and the positive flows follow a zero-truncated NB2. Both take `separable=True` only, and the zero
part's parameters carry the suffix `_zero` (`rho_d_zero`, `rho_o_zero`, `beta_zero`).

Flow counts are usually sparse, and on sparse counts the data barely separate structural from
sampling zeros ({ref}`zero inflation <zinb-models>`): use the ZINB as a panel with pair
effects, or the hurdle.

As panels both take `pair_effects="random"` and `time_effects=True`: on the count part of the ZINB,
and on both parts of the hurdle. A pair effect sits inside the filter and a period effect outside
it, $\log\boldsymbol\mu_t = A^{-1}(X_t\beta + c) + \tau_t\mathbf{1}$.

## Sampling

Every flow model holds pair effects as an index, never as $n^2$ dummy columns, and the separable
ones never form an $n^2 \times n^2$ matrix.

**`SARNegBinFlow(separable=True)`** has no latent field, only $k + 3$ parameters, so its Gibbs
sampler slices the exact NB2 likelihood. With $a = -\log(1-\rho_d)$, $b = -\log(1-\rho_o)$ and
$\theta = \beta / ((1-\rho_d)(1-\rho_o))$, which holds the level of the mean fixed while $\rho$ moves:

| Block | Update |
|---|---|
| θ given a, b, α | slice along each eigenvector of the Fisher information ($\eta$ is linear in θ) |
| (a, b) given θ, α | slice along each eigenvector of their warmup covariance |
| α given y, η | slice on log α |

Pair, origin, destination and period levels are drawn in blocks of their own and carried along by the
θ and (a, b) moves, since otherwise they crawl against each other. `cell_mask` removes cells, such as
the intraunit pairs, from the likelihood. NUTS takes the random levels and the period effects only.

**`SARNegBinFlow`, unrestricted,** uses Pólya–Gamma augmentation:

| Block | Conditional | Update |
|---|---|---|
| ω given β, α, y | Pólya–Gamma | direct draw |
| each ρ given ω, y | one-dimensional, β integrated out | adaptive slice |
| β given ρ, ω, y | normal, on $A^{-1}X$ | direct draw |
| α given y, η | one-dimensional | slice on log α |

At small α the Pólya–Gamma likelihood given ω is far more precise than the NB2 one, and chains that
condition on ω crawl; on a panel of Los Angeles tracts at α ≈ 0.015 the ratio of their information
reached 71. The separable sampler avoids the augmentation for that reason. `NegBinFlow` uses the
same augmentation without the ρ step.

**The ZINB and hurdle flows** augment both parts by Pólya–Gamma. Their $n^2 \times n^2$ effect block
cannot be integrated out at scale, so the sweep holds the pair effects while $\rho$ moves (interweaving
steps that hold the effects and steps that hold their propagated values), draws them by conjugate
gradients, and moves the time-invariant coefficients (intercept, distance, intraunit indicators)
jointly with the effects they trade off against.
