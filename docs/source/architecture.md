# Architecture

This page describes how `neighbayes` is put together and why. It is aimed at
contributors, and at users who want to know what the library is doing on their behalf
before they trust a posterior. For the models themselves see
[Supported Models](models), and for measured numbers see
[Performance](performance/index).

## Design goals

The package is organized around four commitments.

**One implementation of each hard thing.** The log-determinant, the spatial lag, the
effects decomposition, and the diagnostics battery are each written once and shared by
every model that needs them. A new model should be a declaration of its structure, not a
new copy of the machinery.

**Exact by default, approximate on request.** Where an exact computation is affordable,
the defaults take it. Stochastic estimators are available, but a user has to ask for
them — noise in the log-density is a property of the posterior you sample, not an
implementation detail to be chosen silently on a user's behalf.

**Automatic choices are overridable.** The library picks a log-determinant method, a
sampler, a sparse backend, and a set of priors for you. Every one of them can be
replaced by an explicit argument — `logdet_method=`, `sampler=`, `backend=`,
`priors=` — and the resolved log-determinant method is recorded on the model as
`_resolved_logdet_method`. Nothing is chosen in a way you cannot see or change.

**No bespoke result objects.** `fit()` returns an ArviZ `DataTree` (`xarray.DataTree`). The posterior
belongs to the wider PyData ecosystem, not to this package.

## The layers

```text
models/          SAR, SDM, panel FE, flow …  — thin, declarative
  _base/         shared methods + structure strategies
  _mixins/       likelihood-specific model building
  priors.py      frozen dataclasses, inheritance mirrors the models
samplers/        Gibbs samplers, one per (likelihood, structure)
  _registry.py   which pairs have one, and on which backends
  gaussian/, panel/, multilevel/    the Gaussian models
  binary/, negbin/, two_part/       the spatial logit, probit, NB, hurdle and ZINB
  polya_gamma/   the aspatial count panels, and what the count flows take from them
  flow/          the origin-destination flows
  _utils/        chain loops, slice steps, sparse solves
_logdet/         log|I - rho W|: methods, fits, auto-selection
_ops/            sparse/dense linear algebra, Kronecker helpers, backends
diagnostics/     LM tests, decision trees, effects, Bayes factors, spatial CV
dgp/             a simulator for every model
```

Dependencies run downward. `_logdet` and `_ops` know nothing about models; the models
know nothing about which sampler will be used until `fit()` is called.

## Models are declarations

A model class carries almost no code. It states what it *is* through class attributes,
and inherits the behavior from `SharedSpatialMethods` in
[`models/_base/_shared.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/models/_base/_shared.py).
The whole of `SAR`'s structural definition is:

```python
class SAR(GaussianLikelihoodMixin, SpatialModel):
    _priors_cls = SARPriors
    _jacobian_param = "rho"           # the parameter inside log|I - .W|, or None
    _has_wx_in_beta = False           # is the design matrix [X, WX] or just X?
    _model_type = "sar"
    _likelihood = "gaussian"
    _gibbs_key = ("gaussian", "cross_section")
```

Those attributes are what the shared machinery reads. `_jacobian_param` tells the base
class whether to build a log-determinant at all and which parameter to feed it —
`"rho"` for SAR and SDM, `"lam"` for SEM and SDEM, `None` for OLS and SLX, which
therefore skip the Jacobian entirely. `_has_wx_in_beta` drives design matrix assembly and
coefficient labeling.

The payoff is that the differences between the fifty-odd model classes are legible in a
few lines each, and a bug fixed in the shared path is fixed everywhere at once. The cost
is that adding a genuinely novel structure means extending the shared machinery rather
than writing a self-contained class, which is the right trade for a package whose models
are variations on a small number of themes.

### Cross-section and panel share one implementation

A cross-section is the `T = 1` panel. One base class,
[`SpatialModel`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/models/base.py),
parses either kind of data: given time (`time_col`, or `T`), it sorts and stacks the
panel by period, then unit, and applies the within transformation its fixed effects
need; without time it holds `N = n` units and `T = 1` period. The operations that
depend on that layout are isolated in the `SpatialStructure` of
[`models/_base/_structure.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/models/_base/_structure.py):

:::{list-table}
:header-rows: 1
:widths: 30 70

* - operation
  - what it does
* - `spatial_lag(x)`
  - `W` applied within each period of the stacked data (`W @ x` in a cross-section)
* - `batch_spatial_lag(resid)`
  - the same lag for a batch of residual draws, one sparse multiply
* - `W_sparse_NT()`
  - the `(N·T)×(N·T)` block `I_T ⊗ W`, so one multiply lags a stacked panel; `W`
    itself in a cross-section
:::

Everything else is behavior-identical across the two, so panel models inherit the
diagnostics, effects, and prior handling of their cross-sectional counterparts without
re-implementation. The fixed-effects likelihood dimensions (Lee and Yu 2010) reduce to
the cross-section's when there are no effects and `T = 1`.

### Priors mirror model inheritance

Priors are frozen dataclasses in
[`models/priors.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/models/priors.py),
and their inheritance graph tracks the models': `SDMPriors` extends `SARPriors`,
`SDEMPriors` extends `SEMPriors`, and `SARNegBinPriors` extends both `SARPriors` and
`NegBinPriors`. A model declares its prior class as `_priors_cls` and users override
individual hyperparameters through the `priors=` dict. Because the dataclasses are
frozen and typed, an unrecognized prior key is an error rather than a silently ignored
keyword.

## The log-determinant subsystem

The Jacobian $\log|I - \rho W|$ is evaluated at every $\rho$ the sampler proposes, which
makes it the dominant cost in a spatial fit and the reason `_logdet` is a subsystem
rather than a function. Three design decisions shape it.

**Fit once, evaluate many times.** Fitting does the expensive linear algebra, and
evaluating a single $\rho$ afterward takes a few microseconds. This is what makes
exact interpolation competitive: `cheb` on `chol` factorizes at the Chebyshev nodes and
then sums a series; `aaa` factorizes at 14 to 18 values of $\rho$ and keeps about eight
support points. Both need far fewer factorizations than the common practice of
factorizing a dense grid and splining between the results.

**One object, several computational dialects.** The same log-determinant has to be
available as a plain Python float (for the NumPy Gibbs sampler), over an array of draws,
as a gradient, as a PyTensor symbolic expression (for PyMC and NUTS), and under JAX. A
fit is one of four classes in
[`_logdet/_representations.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/_logdet/_representations.py),
one for each kind of array a method ends in (eigenvalues, a Chebyshev series, a rational
function, a cubic spline), and each class evaluates its arrays in every dialect:

:::{list-table}
:header-rows: 1
:widths: 30 70

* - method
  - returns
* - `value(rho)`
  - a float
* - `values(rho)`
  - an array, one value per draw
* - `gradient(rho)`
  - an array of derivatives, one per draw
* - `symbolic(rho)`
  - a PyTensor expression
* - `jax_params()`
  - the arrays, for the function `jax_evaluator` returns
* - `repeated(T)`
  - the same fit counted `T` times, a panel's Jacobian
:::

JAX samplers take the arrays as an argument instead of closing over them, so one
compiled sweep serves every fit of the same shape, including a refit partway through
warmup.

The gradient matters beyond sampling: the direct-effects computation rides the
resolvent identity $\operatorname{tr}(S)/n = 1 - (\rho/n)\,g$ with
$g = \tfrac{d}{d\rho}\log|I-\rho W|$ and $S = (I-\rho W)^{-1}$, so the effects
decomposition needs no $O(n^3)$ eigendecomposition either.

The latest 64 fits are cached by a signature of $W$, the method and the interval, so
refitting a model, or fitting several models on the same graph, reuses the setup.
[`neighbayes.logdet`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/logdet.py)
exposes the classes and the fitting function for use outside the models.

**Auto-selection from the shape of the problem.** A model names its log-determinant
by `logdet_method` (the approximation over ρ) and `logdet_decomp` (what supplies exact
values), and `logdet_key` resolves the pair to one internal key that the fitting
function and the samplers dispatch on. Left to auto, `resolve_logdet_method` picks from the size
and symmetry of $W$: `eigenvalue` below $n=500$; `aaa` on `chol` for undirected $W$
and on `lu` for directed $W$ (KNN, travel time, migration flows) up to $n=60{,}000$; and
`stochastic` above it, where factorization fill-in stops being affordable. The
symmetry test uses `Graph.asymmetry(intrinsic=False)` for libpysal graphs and never
densifies a sparse matrix to check. Both cutoffs are environment variables, and the two
arguments override the choice outright.

## Sampler dispatch

Sampler selection is a module-level dict keyed by `(likelihood, structure)` in
[`samplers/_registry.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/samplers/_registry.py)
— no plugin system and no entry points, because three structures times seven likelihoods
is well below the size at which anything fancier pays for itself. A model names its key
as `_gibbs_key`; a model with no entry simply has no Gibbs sampler, and `fit()` routes
it to NUTS.

The sampler itself is the model's `_fit_gibbs`, which takes the resolved controls and
returns a **finished** `DataTree`. Its `GibbsEntry` records what the base `fit()` needs
to know before calling it:

`backends`
: Which of `{"jax", "numpy"}` the family supports; `"auto"` takes JAX when the family
  supports it and the `backend` extra is installed. The JAX path solves with sparse
  factorizations (sparsax), compiles once per model structure, and draws Pólya–Gamma
  variables exactly (augax), where the NumPy path's draws carry a known bias in the
  `polyagamma` package and warn. The Gaussian random-effects panels, the count panels
  without a spatial term, and a few flow panels are NumPy-only.

`options`
: The family-specific `fit` keywords the sampler accepts, e.g. `slice_width`,
  `store_effects`. The base `fit()` pops exactly these and raises on anything left over,
  replacing a silent `**kwargs` swallow — a misspelled tuning parameter is an error, not
  a setting that quietly did nothing.

`supports_robust`
: Whether the family handles a Student-t likelihood, so the base class can raise one
  clear error instead of each sampler re-checking.

Chains run through one loop per backend. A NumPy sampler is a chain
object with `sweep(tuning)`, one Gibbs sweep, and `draw(pointwise)`, its current values
by name, run by
[`_utils/_sweeps.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/samplers/_utils/_sweeps.py).
A JAX sampler is a function `sweep(state, key, tuning, data)`, compiled and run in chunks
by [`_utils/_jax_utils.py`](https://github.com/knaaptime/neighbayes/blob/main/neighbayes/samplers/_utils/_jax_utils.py).
Both loops can stop halfway through warmup, refit the log-determinant where the chains
have settled, and resume. The Gaussian flows with three free spatial parameters are the
exception: their Metropolis-adjusted Langevin chain keeps its own loop.

### Two samplers behind one object

Most models are estimated by a blocked Gibbs sampler written for this posterior. The
Gaussian families use a partially collapsed sweep (van Dyk & Park, 2008): a conjugate
draw of $\sigma^2$, then $\rho$ by slice sampling $p(\rho \mid \sigma^2, y)$ with
$\beta$ integrated out under its Normal prior, then $\beta \mid \rho, \sigma^2$. The
$\beta$ draw must follow the $\rho$ draw that integrated it out, or the stored
$(\beta, \rho)$ pairs stop being joint draws even though every marginal looks right.
Integrating $\beta$ out is what makes the sampler robust to the strong
$\rho$–$\beta$ correlation that frustrates generic samplers, and it is also why
per-$\rho$ log-determinant cost is the thing worth optimizing. Robust (Student-t)
errors add one block, the scale-mixture variances, and weight every cross-product by
their inverses.

Models without a registered Gibbs sampler are built as PyMC models and sampled with
NUTS. Both paths are reachable from the same object through `fit(sampler=...)`, which
exists so that a Gibbs result can be checked against an independent NUTS result on
identical data — the check the package's own validation notebooks run.

## Backends are a runtime choice, not a fork

There is one model code path. Acceleration is selected at run time and degrades to a
working default rather than an error:

- **PyMC** is optional. The `nuts` extra installs it, for NUTS and the models that have no
  Gibbs sampler. Without it those fits raise an error that names the extra; importing a
  model, its Gibbs sampler, impacts, diagnostics and bridge sampling never ask for it.
- **polyagamma** is optional too, in an extra of its own name. The aspatial count models draw
  Pólya–Gamma variables with it, as do three flow models on NumPy. Those fits check for it
  before they start their chains.
- **JAX** is optional. `backend="auto"` uses it when the `backend` extra is installed and the
  family prefers it, NumPy otherwise. Requesting `"jax"` explicitly without JAX
  installed raises, because a silent downgrade of an explicit request would be
  misleading.
- **Sparse solves** go through `scikit-sparse` in NumPy code, which never imports JAX,
  and through `sparsax` in JAX code. Either way KLU or UMFPACK does the LU, chosen for
  each sparsity pattern by the work per factor entry of its factorization: KLU on the
  sparse graphs of contiguity and few-neighbor KNN weights, UMFPACK once the factor's
  fronts grow dense. The choice depends on the pattern alone, never on a timing, so a
  fixed seed reproduces the same draws.
- **A dense LAPACK fast path** handles small problems: below `NEIGHBAYES_KRON_DENSE_MAX`
  (512), the PyTensor operators solve with `lu_factor` on a dense $I - \rho W$. Dense or
  sparse, one factorization serves both the forward and adjoint solves.

Heavy dependencies load lazily. PyMC and ArviZ together cost roughly three seconds to
import and are needed only when a model is *fit*, never when a model class is
*imported*, so they load through proxies in `_lazy_deps.py` following
[SPEC 1](https://scientific-python.org/specs/spec-0001/). JAX imports stay inside
function bodies for the same reason.

## Every model has a simulator

`neighbayes.dgp` mirrors `neighbayes.models`: each model has a generator that samples
from its data-generating process. This is a deliberate testing strategy rather than a
convenience. Bayesian spatial models have no closed-form answer to check against, so
correctness is established by simulating data with known parameters and confirming the
posterior recovers them, across the whole catalog. The same generators are what make the
documentation reproducible, and what users should reach for when they want to know
whether a specification can identify the effect they care about at their sample size.

## Diagnostics are part of the model, not an add-on

Every fitted model exposes `spatial_diagnostics()`, which runs the battery of Bayesian LM
tests appropriate to its specification — lag, error, WX, joint, and the Neyman-orthogonal
robust variants — defined separately for cross-sectional, GLM, panel, and flow models and
resolved through a registry of test suites. `spatial_diagnostics_decision()` walks those
results through a decision tree and reports both the favored model and the path it took
to reach it, so the recommendation can be audited rather than taken on faith.

`impacts()` decomposes a change in $X$ through the spatial multiplier
$(I - \rho W)^{-1}$ into direct, indirect, and total effects, computed from the posterior
draws. These are distributions, not delta-method approximations — which is much of the
argument for estimating these models in a Bayesian framework in the first place.

## Configuration

Runtime knobs are environment variables so they can be set for a session or a job
without touching model code:

:::{list-table}
:header-rows: 1
:widths: 42 58

* - variable
  - effect
* - `NEIGHBAYES_LOGDET_EIGEN_MAX_N`
  - largest `n` auto-routed to exact eigendecomposition (default 500)
* - `NEIGHBAYES_LOGDET_FACTOR_MAX_N`
  - largest `n` auto-routed to a factorization (default 60000)
* - `NEIGHBAYES_SPARSE_BACKEND`
  - `klu` or `umfpack` for every sparse LU, instead of choosing by the pattern
* - `NEIGHBAYES_KRON_DENSE_MAX`
  - largest `n` for which the PyTensor operators use dense LAPACK (default 512)
* - `NEIGHBAYES_OP_INSTRUMENT`
  - record per-operation timings for profiling
:::

All of these are read at the point of use except `NEIGHBAYES_OP_INSTRUMENT`, which is
snapshotted at import time in `_config.py`.
