# Counts

The count models are negative binomial (NB2): a Poisson with log-mean $\eta_i$ whose disturbance is
the log of a gamma, $\varepsilon_i = \log\gamma_i$, $\gamma_i \sim \operatorname{Gamma}(\alpha, \alpha)$.
A small $\alpha$ means strong overdispersion. The spatial process is on $\eta$.

| Class | Equation |
|---|---|
| `NegBin` | $\eta = X\beta + \varepsilon$ |
| `SARNegBin` | $\eta = (I - \rho W)^{-1}(X\beta + \varepsilon)$ |
| `SEMNegBin` | $\eta = X\beta + (I - \lambda W)^{-1}\varepsilon$ |
| `SDEMNegBin` | $\eta = X\beta + WX\theta + (I - \lambda W)^{-1}\varepsilon$ |

The multiplier carries the gamma disturbance as well as the covariates, as in the Gaussian SAR, and
each spatial model becomes `NegBin` when $\rho$ or $\lambda$ is zero. In `NegBin` the gamma
integrates out, leaving $y_i \sim \operatorname{NegBin}(e^{x_i'\beta}, \alpha)$.

`SARZINB` and `SARHurdleNegBin` add an equation for the zeros.

## Impacts

Impacts are on the log-mean by default, and `impacts(scale="count")` gives them on
the expected count, which averages over the propagated heterogeneity. With $u =
S(\rho)\varepsilon$ and $m = S(\rho)X\beta$,

$$\mathbb{E}\,y_i = e^{m_i}\prod_j \frac{\Gamma(\alpha + S_{ij})}{\Gamma(\alpha)\,\alpha^{S_{ij}}}, \qquad \frac{\partial\,\mathbb{E}\,y_i}{\partial x_{jk}} = \mathbb{E}\,y_i\,S_{ij}\beta_k,$$

so each row of $S$ is scaled by its unit's expected count. The product needs every entry
of $S$, but depends on the parameters only through $(\rho, \alpha)$, so it is computed at a few values
of those and interpolated across the draws, in $\operatorname{atanh}\rho$ and
$\log\alpha$, with no factorization per draw beyond $m$. It is not simulated:
at small $\alpha$ rare draws carry the mean of $e^{u_i}$, and at $\alpha = 0.05$
128 simulations came out 16–29% low at $\rho = 0.7$ and missed the effect entirely at
$\rho = 0.9$. A draw with an entry $S_{ij} \le -\alpha$ (a negative $\rho$ at
small $\alpha$) has no expected count; it is left out of the effects with a
warning. The same holds, with $S$ replaced by $(I - \lambda W)^{-1}$ and no
spillover through the multiplier, for `SEMNegBin` and `SDEMNegBin`, and for the count
part of `SARZINB`. The count part of `SARHurdleNegBin` takes
the same mean less a simulated bounded remainder, which is at most half of it.

An SEM's covariates have no indirect impact on the log-mean, and an SDEM's is $\theta$ times the
mean row sum of $W$.

## Sampling

The Gibbs sampler carries the log-means $\eta$, given which the
disturbances are a sparse linear map and every conditional is log-concave: the
log-means are drawn one at a time by slice on NumPy and a color class at a time
by independence Metropolis–Hastings on JAX (the default), then $\rho$ with
$\beta$ shifted along the least-squares fit of $W\eta$ on $X$, $\beta$ from a
*t* at its Laplace approximation, and $\alpha$. Small counts pin $\eta$ only
loosely, so two moves interweave the parametrization that holds the
disturbances instead (Yu & Meng 2011): $\alpha$ with the standardized
disturbances held, and $\rho$ with the disturbances held. When $\alpha$ is
small and most counts are zero, $\rho$, $\alpha$ and the depth of the zeros'
log-means move together, and every one-parameter move pins them; a last move
draws $\rho$, $\log\alpha$ and the level of $X\beta$ jointly, holding the log-means
at the positive counts and the standardized disturbances at the zeros, by a
slice along the eigenvectors of its Hessian. On a 100 × 100 lattice with 95%
zeros and $\alpha = 0.05$ it raised the effective sample size of $\rho$ from
0.1% to 4.5% of the sweeps.

`SEMNegBin` and `SDEMNegBin` run the same sweep, with $\beta$ shifted so that the disturbances keep
their level as $\lambda$ moves. The spatial models have no NUTS path. `NegBin` samples by NUTS in a
cross-section, and in a panel by Pólya–Gamma Gibbs or NUTS.

The pointwise log-likelihood
(`idata_kwargs={"log_likelihood": True}`) integrates each observation's latent
value out given the others, $p(y_i \mid \theta, \eta_{-i}) = \int p(y_i \mid
\eta_i)\, p(\eta_i \mid \eta_{-i}, \theta)\, d\eta_i$, a one-dimensional
integral over the equations the column of $I - \rho W$ touches. That is the
integrated importance sampling of Li, Qiu, Zhang and Feng (2016), whose weights
PSIS-LOO handles; the likelihood conditional on $\eta_i$ would give degenerate
ones (Merkle, Furr and Rabe-Hesketh 2019). The value is comparable with
`NegBin`'s: both estimate $\sum_i \log p(y_i \mid y_{-i})$.

## Panels

`NegBin` and `SARNegBin` take a panel through `time_col`, or `N` and `T`. In `NegBin` the log-mean is

$$\log \boldsymbol{\mu}_t = X_t\beta + c + \tau_t\mathbf{1}.$$

The unit effects $c$ come from `unit_effects="random"` and the period effects $\tau_t$
from `time_effects=True`. The Gaussian panels' within transform does not carry
to a log link, so the effects are parameters, held as a unit index rather than
dummy columns. The unit effects absorb no column: the intercept and time-invariant
covariates stay in the design. The period effects keep a fixed prior and absorb the
columns that vary only over time.

The unit effects are partially pooled: $c_i \sim N(\mu, \sigma^2)$ with
$\sigma$ learned (a half-$t_3$ prior with scale `unit_effect_sd_scale`,
default 1; the posterior's `unit_effect` and `unit_effect_sd`, or `pair_effect`
and `pair_effect_sd` in the flow panels), so a unit seen in few periods is shrunk
further toward the common mean. Spatial panels typically have many units
and few periods (Elhorst 2014), and there a fixed, wide prior leaves each
unit's level pinned only by its own few periods, which biases $\alpha$ and $\rho$ (the incidental-parameter problem)
and, in a spatial panel, lets $\rho$ drift toward 1, where the filter's
amplification of an unanchored level goes unchecked.

Pooling assumes the effects are unrelated to $X$; when they are not, `mundlak=True` adds the
unit means of the time-varying columns to the design (Mundlak
1978), which absorbs the correlation (in a nonlinear model only approximately).

The Gibbs sampler updates $\sigma$ by interweaving a centered step
($\sigma \mid c$) with a non-centered one ($\sigma \mid \tilde c$,
$\tilde c = (c - \mu)/\sigma$; Yu & Meng 2011), the latter on the exact
likelihood rather than the Pólya–Gamma working one, so no augmentation layer
stands between $\sigma$ and the data (Papaspiliopoulos, Roberts & Sermaidis
2011). That keeps $\sigma$ mixing in the large-$N$, small-$T$ regime, where each
unit's data say little about its effect.

`priors={"alpha_fixed": a}` holds $\alpha$ fixed. In a `NegBin` panel a large value (10–20
times the typical mean count) gives an essentially Poisson model on an exact sampler.

In a `SARNegBin` panel both effects are
inside the filter as in the Gaussian SAR with random effects,
$(I - \rho W)\eta_t = X_t\beta + \tau_t + c + \varepsilon_t$, $c_i \sim
N(\mu, \sigma_c^2)$ with $\sigma_c$ learned; each period's gamma disturbance
propagates through the same filter, so the Jacobian is $T\log|I - \rho W|$.
The sweep runs over the stacked periods, and a unit effect, entering only its
own unit's equations, is drawn from a *t* at its conditional mode. With period
effects and a row-standardized $W$, the target also carries Lee and Yu's (2010)
time-effects term, $-T\log(1 - \rho)$, as the Gaussian panels do: a period
effect inside the filter moves its period's log-mean level by
$\tau_t/(1 - \rho)$, so priors flat on the $\tau_t$ themselves would leave a
factor $1 - \rho$ per period in the marginal of $\rho$ and bias it down
(by about one posterior sd at $N = 100$); the term makes them flat on the
levels.

A cross-section takes no unit effects: with one draw per observation, a unit effect is a
disturbance.

(zinb-models)=
## Zero inflation: `SARZINB`

$$y_i = 0 \text{ if } u_i \le 0, \quad y_i \mid u_i > 0 \sim \operatorname{Poisson}(e^{\eta_i}), \quad (I - \rho_z W_z)u = X_z\beta_z + \varepsilon_z, \quad (I - \rho W)\eta = X\beta + \varepsilon$$

Zero-inflated negative binomial: the zero part says whether a unit is active,
the count part how large an active unit's count is. Each is a SAR with
its own disturbance: the zero part is `SARLogit` ($\varepsilon_z$ logistic; a
unit is active when its utility is positive), the count part `SARNegBin`
($\varepsilon_i = \log\gamma_i$, $\gamma_i \sim \operatorname{Gamma}(\alpha,
\alpha)$). The zero part's parameters are the count part's names with a `_zero`
suffix: `rho_zero` and `beta_zero` in the posterior, `X_zero`, `formula_zero`
and `W_zero` in the constructor, and `beta_mu_zero`, `rho_lower_zero` and so on
in the priors.

The sweep is the samplers of `SARLogit` and `SARNegBin` in turn, coupled through the
zero counts: a zero leaves its unit's activation unknown, so its utility's
side of zero is drawn given the count part, the active side weighted by
$P(y_i = 0 \mid \text{active}) = e^{-e^{\eta_i}}$, and the count part then
observes the active units only. `zero_attribution` is the sampler's
Rao–Blackwellized probability that each zero is structural.
`log_likelihood` integrates both latent values out of each observation, for
LOO. `impacts(equation, scale=...)` reports each part on its link scale (the
default) or its outcome scale: `"probability"` of activation, and `"count"`,
the expected count of an active unit. It runs on NumPy or JAX.

**Identification.** Only the shape of the count distribution separates
structural zeros from sampling zeros. When active units average about one
count, NB with a smaller α explains the zeros nearly as well as zero inflation
does. The zero part is then weakly identified: the posterior of `rho_zero` is
close to its prior, and the Gibbs chain mixes slowly. Repeated periods fix this:
in a panel with unit (or pair) effects, a unit's other periods pin down its
count distribution, and the zeros in excess of it are structural. For "any
versus none" questions on sparse counts, use a hurdle model
({ref}`below <hurdle-models>`), whose zero part is fit to the observed
zeros.

### Panels

A panel has the same two parts in each period, with
structural zeros drawn anew each period, and unit and period effects on the count part
(`unit_effects="random"`, `time_effects=True`, as for the NB panels); the zero
part takes none. Its design `X_zero` may vary over time. In `SARZINB` the
effects enter inside the count part's filter. The aspatial `ZINB` has
$\log\boldsymbol{\mu}_t = X_t\beta + c + \tau_t$ and
$\operatorname{logit}\boldsymbol{\pi}_t = X_{z,t}\beta_z$, sampled by
Pólya–Gamma Gibbs or, with `sampler="nuts"`, as a PyMC model.

(hurdle-models)=
## Hurdle: `SARHurdleNegBin`

$$y_i > 0 \text{ if } u_i > 0, \quad y_i \mid u_i > 0 \sim \operatorname{Poisson}(e^{\eta_i}) \text{ truncated at } 0, \quad (I - \rho_z W_z)u = X_z\beta_z + \varepsilon_z, \quad (I - \rho W)\eta = X\beta + \varepsilon$$

A hurdle separates *whether* a count is positive from *how large* it is when
it is. Each part is a SAR with its own disturbance, $\varepsilon_z$
logistic and $\varepsilon_i = \log\gamma_i$, $\gamma_i \sim
\operatorname{Gamma}(\alpha, \alpha)$. The truncation conditions on $\eta_i$, as
in hurdle models with random effects. The zero part is named as in SARZINB
(`rho_zero`, `beta_zero`, `X_zero`, `W_zero`), and has its own design and weights.

**Hurdle or ZINB.** The hurdle models the probability of a positive count
directly. ZINB splits it into an activation probability and an active unit's
own chance of a positive count, and so can call a zero structural. The data
see that split only through the shape of the positive counts, which on sparse
counts barely constrains it (see SARZINB). The hurdle's zero part is fit to
the observed zeros, so it is identified however sparse the counts are. What it
gives up is the split: its `beta_zero` and `rho_zero` describe whether any count occurs, not
whether a unit is "open". Use the hurdle when the question is "any versus none",
and ZINB, in a panel with unit or pair effects, when the question is
"structurally closed versus open but quiet".

**Sampling.** The parts share nothing: the zero part is `SARLogit` fitted to
$\mathbf 1(y > 0)$, the count part `SARNegBin` observing the positive counts
only, and a sweep is one sweep of each. LOO and impacts work as for `SARZINB`,
the count part's outcome being the expected positive count. It runs on NumPy or JAX.

### Panels

A panel takes unit and period effects (`unit_effects="random"`, `time_effects=True`) in both
parts. In the zero part a unit effect
absorbs the unit's baseline chance of a positive count, so `beta_zero` comes
mostly from within-unit switches between zero and positive periods. The
posterior names the zero part's effects `unit_effect_zero`,
`unit_effect_sd_zero` and `time_effect_zero`. Both parts' unit effects are partially pooled, with their own
learned sds; the pooling is what keeps α and ρ unbiased when units have few
positive periods (about three per unit in simulations, where a fixed, wide
prior gave α at half its true value).

The aspatial `HurdleNegBin`, a panel only, has
$\operatorname{logit} P(y_{it} > 0) = x_{z,it}'\beta_z + c_{z,i} + \tau_{z,t}$ and a zero-truncated
NB2. Its zero part samples by Pólya–Gamma. In the count part the truncation is
augmented exactly: each positive cell gets a geometric count of
the zeros the truncation hid, after which the cell is Pólya–Gamma conjugate.
When the positive counts are mostly ones, the count level and α trade off along
a ridge, so they are drawn jointly by a slice sampler that moves along it.
`sampler="nuts"` fits the same model in PyMC (`HurdleNegativeBinomial`).
