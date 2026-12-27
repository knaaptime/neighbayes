# Log-determinants

The log-determinant $\log|I - \rho W|$ is evaluated at every MCMC draw, and is
the term that makes large problems expensive. Two arguments of the **model**
constructor (not of `fit()`) choose how it is computed, and both samplers
honor them:

- `logdet_method` is the method: `"eigenvalue"` sums over the eigenvalues of
  $W$ from one dense eigendecomposition; `"cheb"`, `"aaa"` and `"spline"`
  interpolate values from a sparse factorization (Chebyshev, AAA rational,
  cubic spline), exact to the interpolant's tolerance; `"stochastic"` is a
  stochastic Chebyshev expansion (Han et al. 2015) that needs no factorization
  and is the one method with sampling error.
- `logdet_decomp` is the factorization an interpolating method uses: `"chol"`
  (sparse Cholesky through scikit-sparse's CHOLMOD, for an undirected $W$) or
  `"lu"` (sparse LU by KLU or UMFPACK, routed by the sparsity pattern, for any
  $W$). `"auto"` takes `"chol"` where the method has it and $W$ is undirected,
  else `"lu"`; `"eigenvalue"` and `"stochastic"` ignore it.

| `logdet_method` | `"chol"` | `"lu"` |
|---|---|---|
| `"cheb"` | ✅ | ✅ |
| `"aaa"` | ✅ | ✅ |
| `"spline"` | — | ✅ |

A pair marked — raises.

## Automatic selection

Leaving both at their defaults auto-selects by size, by
whether $W$ is undirected, and by how much fill-in a sparse factorization would
incur:

| $n$ | $W$ | Chosen | Why |
|---|---|---|---|
| ≤ 500 | any | `eigenvalue` | one $O(n^3)$ eigendecomposition, then $O(n)$ per ρ: exact, and cheap at this size |
| ≤ 60000 | undirected | `aaa` on `chol` | sparse Cholesky at adaptively chosen AAA support points; root-exponential convergence |
| ≤ 60000 | directed | `aaa` on `lu` | the same rational scheme over sparse LU (KLU or UMFPACK): k-nearest-neighbor, travel-time and migration weights |
| > 60000 | any | `stochastic` | no factorization, at the cost of stochastic error |

Size alone does not predict the cost of a factorization: a dense or
hub-dominated graph fills in under Cholesky at any $n$. Before
committing to a factorization the selector estimates
$\mathrm{nnz}(W^2)/\mathrm{nnz}(W)$ in $O(\mathrm{nnz})$; if that exceeds 20 it
warns and falls back to `stochastic`. A KNN-50 graph or a fully dense $W$
at moderate $n$ takes that branch.

## Adaptation

With `logdet_adapt=True` (the default) the Gibbs sampler fits
the log-determinant to where the chains are halfway through warmup: an
interpolant is refit on that ρ range (recorded in
`idata.attrs["logdet_refit_window"]`), AAA adds factorizations near a
singularity, and `stochastic` grows its probe pool until the bias it leaves is
small against the posterior sd.

## Flows

The unrestricted three-ρ flow models have one method, `"aaa"`. It fits
$\log|I - \mu W|$ once, from 48 sparse factorizations on `chol` or `lu`; the
poles and residues of that fit give the $n^2 \times n^2$ log-determinant and its
gradient in closed form, at the same cost for every $n$. The separable flows factor
the log-determinant into $n \times n$ terms and take the single-$W$ methods above.

## Cutoffs

Environment variables set the cutoffs:
`NEIGHBAYES_LOGDET_EIGEN_MAX_N` (default 500),
`NEIGHBAYES_LOGDET_FACTOR_MAX_N` (default 60000), and
`NEIGHBAYES_LOGDET_MAX_FILLIN_RATIO` (default 20).
