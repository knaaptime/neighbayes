(multilevel-models)=
# Multilevel models

`Multilevel` fits a Gaussian cross-section of units nested in one or more levels of groups:

$$\theta_\ell = \rho_\ell W_\ell \theta_\ell + X_\ell \beta_\ell + \Delta_\ell \theta_{\ell+1} + \varepsilon_\ell, \quad \varepsilon_\ell \sim N(0, \sigma_\ell^2 I), \quad \ell = 0, \dots, L, \quad \theta_0 \equiv y$$

Units (level 0) nest in groups (level 1), which nest in larger groups, up to
level $L$: schools in districts in states, tracts in counties in states. Each
level has its own graph $W_\ell$, covariates $X_\ell$, innovation sd
$\sigma_\ell$ and process, and each level's effect $\theta_\ell$ enters the
equation of the level below through $\Delta_\ell$, which maps a row to its
parent. A level's `process` is one of the acronyms used everywhere else. In
place of the lag (`"SAR"`, the default), any level may carry an error process
(`"SEM"`),
$\theta_\ell = X_\ell\beta_\ell + \Delta_\ell\theta_{\ell+1} + v_\ell$ with
$v_\ell = \lambda_\ell W_\ell v_\ell + \varepsilon_\ell$, or none (`None`), and
any level may add the Durbin terms $W_\ell X_\ell$ (`"SDM"`, `"SDEM"`, `"SLX"`).

Every graph spans all groups at its level, whatever their parent: a West Texas
county neighbors New Mexico counties. Because each level's effect passes
through the filter of the level below, a shift at the top reaches the units
through every filter beneath it. With a lag at every level the model solves to

$$y = S_0\big(X_0\beta_0 + \varepsilon_0 + \Delta_0 S_1(X_1\beta_1 + \varepsilon_1 + \Delta_1 S_2(X_2\beta_2 + \varepsilon_2))\big), \qquad S_\ell = (I - \rho_\ell W_\ell)^{-1},$$

so a Texas policy spreads into Oklahoma's border districts and from there into
their schools. With two levels this chain and an additive entry of the effects
coincide, and the model nests the two-level hierarchical SAR models: Dong &
Harris's HSAR (a lag at the units, an error process with no covariates above),
the dual spatial-error model of Wolf et al. (spvcm), and Lacombe & McIntyre's
upper-level lag or error with Durbin terms. The units carry the only intercept;
upper levels drop theirs, since through row-standardized filters constants at
different levels are confounded.

```python
from neighbayes.models import Level, Multilevel

m = Multilevel(
    Level("score ~ frl + log_enroll", data=schools, W=W_schools),         # level 0
    Level("~ income + segregation", data=districts, W=W_districts,
          key="district_id"),                                             # level 1
    Level("~ spending", data=states, W=W_states, key="fips",
          process="SEM"),                                                 # level 2
)
idata = m.fit()
```

A level's position is its index $\ell$. `key` names the id column shared with
the level below; it is looked up in the level below's data, then in the units'
data, where strict nesting is checked. A Graph's ids order a level's groups (its
data are reindexed to them). In matrix mode, `groups` gives each lower row's
parent label. The posterior follows the levels: `rho_ℓ` (or `lam_ℓ` for an
error process), `beta_ℓ`, `sigma_ℓ`, and the effects `theta_ℓ` (coordinate
`group_ℓ`).

## Priors

$\sigma_0^2 \sim \text{Inv-}\Gamma(2, s_w^2)$, the data-informed prior
of the single-level models with $s_w^2$ the pooled variance of $y$ within level-1
groups: $\operatorname{Var} y$ would also count the upper levels' variance and
bias $\sigma_0$ upward when those levels are strong. Each upper level's
$\sigma_\ell \sim \text{half-}t_3(0, \operatorname{sd} y)$, since every level's effects are in
the outcome's units. Each level's $\beta_\ell$ takes the priors of Gelman et al. (2008), and each
$\rho_\ell$ a uniform prior on its graph's stability bounds. See `MultilevelPriors`.

## Sampling

Given the $\rho$'s and $\sigma$'s, the coefficients of every level
and all the effects are jointly Gaussian with a sparse precision, so the Gibbs
sampler draws them in one sparse Cholesky block. Drawing them together removes
the ridge between the units' intercept and the mean of the effects. Every
$\rho_\ell$ and upper-level $\sigma_\ell$ is drawn from its conditional with that
block integrated out (`parametrization="collapsed"`, the default), at one
refactorization per evaluation. Three other schemes update the upper levels'
$\rho_\ell$ and $\sigma_\ell$ given the block instead:

- `"centered"`, given the effects;
- `"noncentered"`, given the standardized innovations $\varepsilon_\ell/\sigma_\ell$, a move that needs no Jacobian;
- `"interweave"`, both in turn (Yu & Meng 2011).

These need only the block's conditional, so they carry over to non-Gaussian
likelihoods.

On a three-level lag model with 16 units per group, the collapsed scheme gave
7–14× the effective sample size of interweaving for the upper levels' $\rho$
and $\sigma$, and the most per second.

`backend="jax"`, the default when JAX is installed, runs the same sweep
compiled, using sparsax's CHOLMOD and LU. When the top level is small (a few
dozen states, say), its $\rho$ and $\sigma$ are updated through a dense Schur
complement, which spares the large factorizations. The sweep is compiled once
per model structure and reused by later fits, including fits to new data of
the same shape, so a simulation study pays for compilation once. Per sweep it
ran:

- 2–10× faster than NumPy with about 600 units;
- 1.5–4× faster with 14,400 units, where the collapsed scheme's cost is
  CHOLMOD's own factorization.

`sampler="nuts"` fits the same model with non-centered effects. Gibbs and NUTS agree
across lag, error and no-process configurations. The units' intercept is
heavy-tailed: its spread grows as the top level's $\rho$ nears 1, where NUTS
diverges.

## Impacts

`impacts(level=ℓ)` reports the impacts of level $\ell$'s
covariates on the units, through the composed multiplier
$S_0\Delta_0 S_1 \cdots \Delta_{\ell-1}S_\ell$, where $S_m$ is the identity for a
level with an error process or none:

- *direct*: the mean effect on a unit of a shift in its own group;
- *total*: the mean effect of a shift in every group;
- *indirect*: the difference, which is what reaches a unit from other groups through the filters.

`on="level"` gives the impacts on $\theta_\ell$ itself, through $S_\ell$ alone.
The own-group trace is exact up to `exact_max` groups and estimated with
Rademacher probes above.
