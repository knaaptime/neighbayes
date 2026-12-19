r"""JAX-accelerated Gibbs sampler for reduced-form SAR Negative Binomial.

The reduced-form model has no latent η field and no σ² parameter:

.. math::

    y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \qquad
    \mu = \exp\{(I - \rho W)^{-1} X\beta\}

This is the canonical spatial-econometric SAR-NB specification (LeSage &
Pace 2009).

Architecture
------------
Each chain runs JIT-compiled chunks of Gibbs sweeps (a ``lax.scan``)
from its own thread, so chains run in parallel on separate cores (see
:func:`..._utils._jax_utils.run_chains_chunked`).  PG draws use
``augax.pg_sample`` (on-device) when installed; otherwise the ``polyagamma`` C
extension is called via ``jax.pure_callback``.  Both produce exact
PG(h, z) draws for any h (integer or non-integer), eliminating the
systematic mean bias of the truncated Gamma-series approximation that
caused α to collapse over many Gibbs iterations.
- **ρ draw**: JAX slice sampling with a shift-invert Krylov basis.
  The basis is built once per sweep at the current ρ via LU
  factorization; each slice-candidate density evaluation is a cheap
  O(m·n·k) Horner polynomial — no linear solve, no autodiff needed.
- **β draw**: Conjugate Gaussian with intercept reparameterization
  δ₀ = β₀/(1−ρ) to break the ρ–β₀ posterior correlation.
- **α draw**: JAX-compiled slice sampling on log(α).

References
----------
Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference
for logistic models using Pólya–Gamma latent variables.
*Journal of the American Statistical Association*, 108(504), 1339–1349.
"""

from __future__ import annotations

import numpy as np

from ..._jax_dispatch import ensure_x64
from .._utils._beta_prior import beta_prior_precision

# Safety factor applied to the estimated radius of convergence.
# Matches _SERIES_RADIUS_SAFETY in _spatial_normal.py.
_KRYLOV_RADIUS_SAFETY = 0.6


def _series_radius_jax(V_stack, safety: float = _KRYLOV_RADIUS_SAFETY):
    """JAX-compatible estimate of the usable |Δρ| from the Krylov coefficients.

    JIT-safe port of :func:`..._spatial_normal._series_radius`: the series
    :math:`\\sum_j \\Delta\\rho^j U_j` converges inside
    :math:`|\\Delta\\rho| < R` with :math:`R^{-1} = \\limsup_j \\|U_j\\|^{1/j}`
    (Cauchy–Hadamard).  The root test uses
    :math:`(\\|U_0\\| / \\|U_j\\|)^{1/j}` for ``j = 1..m``, returning the
    minimum (most conservative) radius scaled by ``safety``.

    This matters because near the boundary (e.g. ρ ≈ −1 with
    λ_min(W) = −1), the spectral radius of ``A_c⁻¹W`` explodes, and a
    fixed ``krylov_dmax`` can exceed the true convergence radius —
    producing diverged density evaluations that trap the slice sampler.
    """
    import jax.numpy as jnp

    norms = jnp.array([jnp.linalg.norm(V_stack[j]) for j in range(V_stack.shape[0])])
    n0 = jnp.maximum(norms[0], jnp.float64(1e-300))
    j = jnp.arange(1, norms.shape[0], dtype=jnp.float64)
    radii = (n0 / jnp.maximum(norms[1:], jnp.float64(1e-300))) ** (1.0 / j)
    return jnp.float64(safety) * jnp.min(radii)


# ---------------------------------------------------------------------------
# Krylov basis: build and evaluate
# ---------------------------------------------------------------------------


def _build_sparse_ctx(W_sparse, n) -> dict:
    """Build the sparse LU solve context for ``I − ρW`` (never densify W).

    Returns the constant COO pattern of ``I − ρW`` with aligned value vectors
    (so ``Ax(ρ) = eye_vals − ρ·w_vals``) and a BCOO ``W`` for sparse matvecs.
    The fill-reducing symbolic analysis is cached inside sparsax, keyed on the
    (constant) sparsity pattern, so it is computed once and reused for every
    numeric factorization across the whole run.
    """
    from jax.experimental import sparse as jsparse

    from ._flow_jax import build_sar_pattern

    pat = build_sar_pattern(W_sparse, n)
    pat["W_bcoo"] = jsparse.BCOO.from_scipy_sparse(W_sparse.tocsr())
    return pat


def _sparse_solve_parts(sparse_ctx):
    """Host side of the sparse ``I − ρW`` solve: ``(lu_solve, arrays)``.

    ``lu_solve`` is sparsax's KLU or UMFPACK solve, as
    :func:`.._utils._sparsax_lu.sparsax_lu` routes this pattern.
    It is a module-level function, so a sweep that closes over it keeps a
    stable identity and its compiled program can be reused; the arrays reach
    the sweep as data, through :func:`_bind_sparse_solvers`.  Both backends are
    vmap-safe and reuse their numeric factorization by content (see
    ``set_sparsax_lu_cache_size``: the factor cache must hold at least one
    factor per chain for that reuse to land).
    """
    import jax.numpy as jnp

    from .._utils._sparsax_lu import sparsax_lu

    arrays = {
        "Ai": jnp.asarray(sparse_ctx["Ai"], jnp.int32),
        "Aj": jnp.asarray(sparse_ctx["Aj"], jnp.int32),
        "eye": jnp.asarray(sparse_ctx["eye_vals"]),
        "w": jnp.asarray(sparse_ctx["w_vals"]),
        "W": sparse_ctx["W_bcoo"],
    }
    # Route on a mid-range ρ; the probe must factorize a nonsingular matrix.
    lu_solve = sparsax_lu(
        arrays["Ai"], arrays["Aj"], sparse_ctx["W_bcoo"].shape[0]
    ).solve
    return lu_solve, arrays


def _bind_sparse_solvers(lu_solve, arrays):
    """``(solve, matvec_W)`` over the sparse arrays: ``(I − ρW)⁻¹ rhs`` and ``W v``."""

    def solve(rho, rhs):
        return lu_solve(
            arrays["Ai"], arrays["Aj"], arrays["eye"] - rho * arrays["w"], rhs
        )

    def matvec_W(v):
        return arrays["W"] @ v

    return solve, matvec_W


def _make_sparse_solvers(sparse_ctx):
    """Build vmap-safe sparse-LU solve closures over a sparse context (W never densified).

    Returns ``(solve, matvec_W)``: ``solve(rho, rhs)`` → ``(I − ρW)⁻¹ rhs`` via
    sparsax's sparse LU, ``matvec_W(v)`` → ``W @ v`` via BCOO.  The closures
    hold the arrays; a sweep meant to be compiled once per structure takes them
    as data instead (:func:`_sparse_solve_parts`, :func:`_bind_sparse_solvers`).
    """
    return _bind_sparse_solvers(*_sparse_solve_parts(sparse_ctx))


def prior_precision_and_mean(mu, sigma, dim, cov=None):
    """``(V₀⁻¹, μ)``: the prior precision as a ``dim × dim`` float64 matrix (the
    inverse of ``cov`` when given, else ``diag(1/σ²)``) and the mean."""
    import jax.numpy as jnp

    mean, prec, _ = beta_prior_precision(mu, sigma, cov, dim)
    return jnp.asarray(prec, dtype=jnp.float64), jnp.asarray(mean, dtype=jnp.float64)


def reparam_prior_jax(V0, mu0, intercept_col, scale, reparam):
    """The prior on δ when the intercept is drawn as δ₀ = β₀/scale: β = Dδ with D
    the identity but ``scale`` at the intercept, so precision D V₀⁻¹ D and mean
    D⁻¹μ₀.  A 1-D ``V0`` is read as a diagonal precision."""
    import jax.numpy as jnp

    V0 = jnp.diag(V0) if V0.ndim == 1 else V0
    k = V0.shape[0]
    d = jnp.where(reparam & (jnp.arange(k) == intercept_col), scale, 1.0)
    return V0 * d[:, None] * d[None, :], mu0 / d


def _build_krylov_basis_jax(solve1, X_jax, matvec_W, n, k, degree):
    """Build a shift-invert Krylov basis at the current A_c in JAX (sparse).

    Solves (m+1) RHS to build ``V_stack[j] = A_c⁻¹ (W V_{j-1})`` for
    ``j = 1..m`` with ``V_0 = A_c⁻¹ X``.  ``W`` is never densified: the
    ``W @ V_j`` products go through the sparse ``matvec_W`` (BCOO) and each
    solve through the unary ``solve1``.  Taking ``solve1`` as a unary
    ``rhs -> A_c⁻¹ rhs`` decouples the basis from how ``A_c`` is parameterized
    (single-ρ SAR vs 3-ρ flow) and from the sparsax call convention.

    Parameters
    ----------
    solve1 : callable ``(rhs) -> A_c⁻¹ rhs``
        Solve against the fixed base matrix ``A_c`` (closes over ρ / the
        factorization).
    X_jax : jax.numpy.ndarray, shape (n, k)
        Design matrix.
    matvec_W : callable ``(v) -> W @ v``
        Sparse (BCOO) matvec in the basis direction.
    n, k : int
        Spatial units and regression coefficients.
    degree : int
        Krylov degree m (number of correction terms beyond V_0).

    Returns
    -------
    V_stack : jax.numpy.ndarray, shape (m+1, n, k)
        Krylov basis vectors.
    """
    import jax.numpy as jnp

    m = degree
    V_stack = jnp.empty((m + 1, n, k), dtype=jnp.float64)

    # V_0 = A_c⁻¹ X
    V_stack = V_stack.at[0].set(solve1(X_jax))

    # V_{j+1} = A_c⁻¹ (W @ V_j)
    for j in range(m):
        Wv = matvec_W(V_stack[j])
        V_stack = V_stack.at[j + 1].set(solve1(Wv))

    return V_stack


def _eval_U_from_basis_jax(V_stack, drho):
    """Evaluate U(ρ_c + Δρ) ≈ Σ (Δρ)ʲ V_j via Horner's method.

    Parameters
    ----------
    V_stack : jax.numpy.ndarray, shape (m+1, n, k)
        Krylov basis vectors.
    drho : jax.numpy.ndarray (scalar)
        Δρ = ρ − ρ_c.

    Returns
    -------
    U : jax.numpy.ndarray, shape (n, k)
        Approximate (I − ρW)⁻¹ X.
    """

    m = V_stack.shape[0] - 1
    # Horner: V_m + drho*(V_{m-1} + drho*(... + drho*V_0))
    result = V_stack[m]
    for j in range(m - 1, -1, -1):
        result = V_stack[j] + drho * result
    return result


# ---------------------------------------------------------------------------
# β-marginalized ρ log-density (Krylov-accelerated)
# ---------------------------------------------------------------------------


def _rho_log_density_marginal_jax(
    rho_val,
    V_stack,
    rho_basis,
    omega,
    y_jax,
    alpha,
    V0_inv,
    mu0,
    intercept_col,
    krylov_dmax,
    X_jax=None,
    solve_at=None,
    off=0.0,
):
    """β-marginalized log-density of ρ for the reduced form.  ``off`` is the
    offset, added to the log mean outside the filter.

    Evaluates U(ρ) via the Krylov basis when |Δρ| ≤ dmax,
    otherwise falls back to a direct sparse sparsax solve (``solve_at``).
    This matches the NumPy path's direct-solve fallback and ensures the
    slice sampler can explore the full ρ support.

    The density is:

    .. math::

        \\log p(\\rho \\mid \\omega, \\alpha, y) =
        -\\frac{1}{2} \\log|M| - \\frac{1}{2}(r^T \\Omega r - w^T w)
        + \\text{Jacobian}

    where U = (I−ρW)⁻¹X, M = V₀⁻¹ + UᵀΩU, s = κ/ω + log(α),
    r = s − Uμ₀, w = L⁻¹v, v = UᵀΩr.

    No log|I−ρW| term — it cancels when β is marginalized out.
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular

    k = V_stack.shape[2]

    # Reject candidates where I − ρW is numerically singular.  For
    # row-standardized W (λ_max = 1, λ_min = −1), the smallest eigenvalue
    # of I − ρW is 1 − |ρ|, so |ρ| > 1 − ε makes KLU fail.  The ρ bounds
    # already exclude the exact boundary, but the direct-solve fallback
    # can still propose candidates close enough to fail KLU.
    _singular = jnp.abs(rho_val) > 0.995

    # Clamp the configured dmax to the Krylov basis' actual convergence radius.
    # Near the boundary (ρ ≈ ±1) the spectral radius of A_c⁻¹W explodes, so the
    # fixed dmax can exceed the Neumann series' radius of convergence — producing
    # diverged density evaluations that trap the slice sampler at the boundary.
    safe_dmax = jnp.minimum(krylov_dmax, _series_radius_jax(V_stack))

    # Evaluate U(ρ) via Krylov basis when within safe radius, else direct solve
    drho = rho_val - rho_basis
    use_basis = jnp.abs(drho) <= safe_dmax

    U_krylov = _eval_U_from_basis_jax(V_stack, drho)

    # Direct sparse solve fallback (sparsax; correct for any ρ)
    has_fallback = (X_jax is not None) and (solve_at is not None)
    if has_fallback:
        # Use lax.cond (not jnp.where) so the direct solve is only evaluated
        # when actually needed — jnp.where executes both branches under JIT.
        # Clamp ρ away from the singular boundary for the direct solve to
        # avoid KLU failures on near-singular I − ρW (ρ ≈ ±1).  Candidates
        # beyond the clamp are rejected as -inf by the _singular guard below.
        _rho_clamped = jnp.clip(rho_val, -0.995, 0.995)
        U = jax.lax.cond(
            use_basis,
            lambda _: U_krylov,
            lambda _: solve_at(_rho_clamped, X_jax),
            operand=None,
        )
    else:
        U = U_krylov

    # Intercept reparameterization: δ₀ = β₀/(1−ρ)
    reparam = (intercept_col >= 0) & (jnp.abs(rho_val) > 1e-8)
    scale = 1.0 - rho_val

    # Apply reparameterization: replace intercept column of U
    U_rp = jnp.where(
        reparam,
        U.at[:, intercept_col].set(1.0),
        U,
    )
    V0_inv_rp, mu0_rp = reparam_prior_jax(V0_inv, mu0, intercept_col, scale, reparam)

    # Working quantities; psi = eta + off - log(alpha)
    log_alpha = jnp.log(alpha) - off
    kappa = 0.5 * (y_jax - alpha)
    s = kappa / omega + log_alpha
    r = s - U_rp @ mu0_rp

    # M = V₀⁻¹ + UᵀΩU  (k × k)
    Uw = U_rp * omega[:, None]  # (n, k)
    M = U_rp.T @ Uw
    M = M + V0_inv_rp

    v = Uw.T @ r  # UᵀΩr

    # Cholesky of M
    M_reg = M + 1e-10 * jnp.eye(k)
    L_M = jnp.linalg.cholesky(M_reg)
    w = solve_triangular(L_M, v, lower=True)
    quad_pen = w @ w
    rOr = jnp.dot(r, omega * r)
    log_det_M = 2.0 * jnp.sum(jnp.log(jnp.diag(L_M)))

    result = -0.5 * log_det_M - 0.5 * (rOr - quad_pen)

    # Jacobian for intercept reparameterization
    result = jnp.where(reparam, result + jnp.log(scale), result)

    # Reject candidates where I − ρW is numerically singular (KLU would fail).
    result = jnp.where(_singular, -jnp.inf, result)

    # Reject if outside Krylov radius AND no fallback available
    if not has_fallback:
        result = jnp.where(use_basis, result, -jnp.inf)

    return result


# ---------------------------------------------------------------------------
# JAX slice sampler for ρ
# ---------------------------------------------------------------------------


def _slice_sample_rho_jax(
    rho_current,
    V_stack,
    rho_basis,
    omega,
    y_jax,
    alpha,
    V0_inv,
    mu0,
    intercept_col,
    rho_lower,
    rho_upper,
    krylov_dmax,
    slice_width,
    key,
    X_jax=None,
    solve_at=None,
    return_steps=False,
    off=0.0,
):
    """1-D slice sampler for ρ using jax.lax.while_loop.

    Parameters
    ----------
    rho_current : jax.numpy.ndarray (scalar)
        Current ρ value.
    V_stack, rho_basis : Krylov basis at current ρ.
    omega, y_jax, alpha, V0_inv, mu0, intercept_col :
        Passed to the log-density.
    rho_lower, rho_upper : float
        Support bounds.
    krylov_dmax : float
        Maximum |Δρ| for Krylov approximation.
    slice_width : jax.numpy.ndarray (scalar)
        Stepping-out width for the slice sampler.
    key : jax.random.PRNGKey
        JAX random key.
    X_jax, solve_at :
        Passed to the log-density for the direct sparse-solve fallback
        when candidates are outside the Krylov radius.
    return_steps : bool, default False
        Also return the left and right step-out counts, which drive the
        warmup width adaptation.

    Returns
    -------
    rho_new : jax.numpy.ndarray (scalar)
        New ρ value.
    steps_left, steps_right : jax.numpy.ndarray (scalar)
        Step-out counts; returned only when ``return_steps``.
    """
    import jax
    import jax.numpy as jnp

    def log_density(rho_val):
        return _rho_log_density_marginal_jax(
            rho_val,
            V_stack,
            rho_basis,
            omega,
            y_jax,
            alpha,
            V0_inv,
            mu0,
            intercept_col,
            krylov_dmax,
            X_jax=X_jax,
            solve_at=solve_at,
            off=off,
        )

    log_y0 = log_density(rho_current)

    # Draw vertical level
    key, subkey = jax.random.split(key)
    log_u = log_y0 + jnp.log(jax.random.uniform(subkey, dtype=jnp.float64))

    # Stepping out: initialize [L, R]
    key, subkey = jax.random.split(key)
    u_rand = jax.random.uniform(subkey, dtype=jnp.float64)
    w = slice_width
    L = jnp.maximum(rho_current - u_rand * w, rho_lower)
    R = jnp.minimum(L + w, rho_upper)

    # Step out left
    def step_out_left_cond(carry):
        L_val, _ = carry
        return (L_val > rho_lower) & (log_density(L_val) > log_u)

    def step_out_left_body(carry):
        L_val, count = carry
        return (jnp.maximum(L_val - w, rho_lower), count + 1.0)

    L_final, steps_left = jax.lax.while_loop(
        step_out_left_cond, step_out_left_body, (L, jnp.float64(0.0))
    )

    # Step out right
    def step_out_right_cond(carry):
        R_val, _ = carry
        return (R_val < rho_upper) & (log_density(R_val) > log_u)

    def step_out_right_body(carry):
        R_val, count = carry
        return (jnp.minimum(R_val + w, rho_upper), count + 1.0)

    R_final, steps_right = jax.lax.while_loop(
        step_out_right_cond, step_out_right_body, (R, jnp.float64(0.0))
    )

    # Shrinkage
    def shrink_cond(carry):
        _, _, _, _, done = carry
        return ~done

    def shrink_body(carry):
        L_val, R_val, key_val, x_best, _ = carry
        key_val, subkey = jax.random.split(key_val)
        x_new = L_val + jax.random.uniform(subkey, dtype=jnp.float64) * (R_val - L_val)
        log_dens_new = log_density(x_new)
        accepted = log_dens_new > log_u
        L_new = jnp.where(x_new < rho_current, x_new, L_val)
        R_new = jnp.where(x_new >= rho_current, x_new, R_val)
        collapsed = (R_new - L_new) < 1e-15
        done = accepted | collapsed
        x_best = jnp.where(accepted, x_new, x_best)
        return (L_new, R_new, key_val, x_best, done)

    _, _, _, rho_new, _ = jax.lax.while_loop(
        shrink_cond,
        shrink_body,
        (L_final, R_final, key, rho_current, jnp.bool_(False)),
    )

    if return_steps:
        return rho_new, steps_left, steps_right
    return rho_new


# ---------------------------------------------------------------------------
# Core Gibbs step builder
# ---------------------------------------------------------------------------


def _make_reduced_gibbs_step(
    n,
    k,
    *,
    lu_solve,
    intercept_col=0,
    krylov_degree=8,
    krylov_reuse=True,
    alpha_fixed=False,
):
    """Build a JIT-compiled reduced-form Gibbs step (ω → ρ → β → α).

    The PG ω draw uses ``jax.pure_callback`` to call the exact C
    extension ``random_polyagamma``, which produces exact PG(h, z)
    draws for any h (integer or non-integer).  This eliminates the
    systematic bias of the Gamma-series approximation that caused
    α to collapse over many Gibbs iterations.

    The step closes over static settings only — sizes, flags and the routed
    LU function — and takes everything data-dependent as its ``data``
    argument (:func:`_reduced_data`), so one compiled program serves every fit
    of the same structure.

    Parameters
    ----------
    n : int
        Number of spatial units.
    k : int
        Number of regression coefficients.
    lu_solve : callable
        The routed sparse LU solve (:func:`_sparse_solve_parts`).
    intercept_col : int, default 0
        Column index of the intercept in X. Set to -1 to disable
        the reparameterization.
    krylov_degree : int, default 8
        Krylov basis degree m for the shift-invert polynomial
        approximation of (I − ρW)⁻¹X.
    krylov_reuse : bool, default True
        Reuse the basis while ρ moves less than 0.15.
    alpha_fixed : bool, default False
        Hold α at ``data["alpha_fixed"]`` instead of sampling it.

    Returns
    -------
    gibbs_step : callable
        A JIT-compiled function with signature::

            gibbs_step(state, key, slice_width, data) -> (new_state, eta, rho_steps)

        where ``state`` is a dict with keys ``beta``, ``rho``, ``alpha``,
        ``omega``, ``V_stack``, ``rho_basis``; ``key`` is a JAX PRNG key;
        ``slice_width`` is the ρ slice's stepping-out width; ``eta`` is the
        fitted latent index at the new state; and ``rho_steps`` is the
        ``(left, right)`` pair of step-out counts from the ρ slice.
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import cho_solve, solve_triangular

    ensure_x64()

    # Pólya-Gamma: augax (on-device, exact) or numpy C extension fallback.
    from .._utils._jax_utils import make_pg_draw

    _draw_pg = make_pg_draw()

    _intercept_col = intercept_col
    _krylov_degree = krylov_degree
    _reuse_threshold = jnp.float64(0.15) if krylov_reuse else jnp.float64(0.0)
    V_stack_init = jnp.zeros((krylov_degree + 1, n, k), dtype=jnp.float64)

    @jax.jit
    def gibbs_step(state, key, slice_width, data):
        """One reduced-form Gibbs sweep: ω → ρ (slice+Krylov) → β → α.

        Parameters
        ----------
        state : dict
            Current state with keys ``beta``, ``rho``, ``alpha``,
            ``omega``.
        key : jax.random.PRNGKey
            JAX random key.
        slice_width : jax.numpy.float64
            Stepping-out width for the ρ slice sampler.
        data : dict
            The model's arrays (:func:`_reduced_data`).

        Returns
        -------
        new_state : dict
            Updated state.
        accept : jax.numpy.float64
            Always 1.0 (slice sampling always accepts).
        """
        beta = state["beta"]
        rho = state["rho"]
        alpha = state["alpha"]
        y_jax, X_jax, off = data["y"], data["X"], data["off"]
        V0_inv, mu0 = data["V0_inv"], data["mu0"]
        rho_lower_jax, rho_upper_jax = data["rho_lower"], data["rho_upper"]
        alpha_sigma_jax, alpha_nu_jax = data["alpha_sigma"], data["alpha_nu"]
        _krylov_dmax = data["krylov_dmax"]
        _solve, _matvec_W = _bind_sparse_solvers(lu_solve, data["sparse"])

        key_rho, key_beta, key_alpha = jax.random.split(key, 3)

        # ── Krylov basis: reuse or rebuild ──
        # The basis at rho_basis is valid for |rho - rho_basis| < krylov_dmax.
        # When |Δρ| < reuse_threshold, skip the sparsax factorization + (m+1)
        # solves and evaluate η via the Horner polynomial instead.
        V_stack_prev = state.get("V_stack", jnp.zeros_like(V_stack_init))
        rho_basis_prev = state.get("rho_basis", jnp.float64(jnp.inf))
        _drho_check = rho - rho_basis_prev

        # Clamp ρ away from the singular boundary before building the Krylov
        # basis — sparsax's LU fails on near-singular I − ρW (ρ ≈ ±1).
        # Matches the NumPy path's try/except fallback to ρ = 0.
        _rho_safe = jnp.clip(rho, -0.995, 0.995)

        def _rebuild_basis(_):
            V = _build_krylov_basis_jax(
                lambda rhs: _solve(_rho_safe, rhs),
                X_jax,
                _matvec_W,
                n,
                k,
                _krylov_degree,
            )
            _eta = V[0] @ beta
            return V, _rho_safe, _eta

        def _reuse_basis(_):
            _U = _eval_U_from_basis_jax(V_stack_prev, _drho_check)
            _eta = _U @ beta
            return V_stack_prev, rho_basis_prev, _eta

        V_stack, rho_basis, eta = jax.lax.cond(
            # Only inside the basis' own series radius: beyond it the Horner
            # evaluation of U(ρ) diverges.
            jnp.abs(_drho_check)
            < jnp.minimum(_reuse_threshold, _series_radius_jax(V_stack_prev)),
            _reuse_basis,
            _rebuild_basis,
            operand=None,
        )

        # ── Block 0: ω ~ PG(y + α, η) ──
        key, key_pg = jax.random.split(key)
        h = jnp.maximum(y_jax + alpha, 1e-3)
        z = jnp.clip(eta + off - jnp.log(alpha), -20.0, 20.0)
        omega = _draw_pg(h, z, key_pg)

        # ── Block 1: ρ — slice sampling with Krylov basis ──

        # Krylov basis + direct-solve fallback: the safe_dmax clamping inside
        # _rho_log_density_marginal_jax restricts the Krylov region to the
        # actual convergence radius, and the sparsax direct solve evaluates
        # candidates outside that region.  This matches the NumPy path's
        # conditional fallback and lets the sampler traverse the full ρ support.
        rho_new, steps_left, steps_right = _slice_sample_rho_jax(
            rho_current=rho,
            V_stack=V_stack,
            rho_basis=rho_basis,
            omega=omega,
            y_jax=y_jax,
            alpha=alpha,
            V0_inv=V0_inv,
            mu0=mu0,
            intercept_col=_intercept_col,
            rho_lower=rho_lower_jax,
            rho_upper=rho_upper_jax,
            krylov_dmax=_krylov_dmax,
            slice_width=slice_width,
            key=key_rho,
            X_jax=X_jax,
            solve_at=lambda rho_val, rhs: _solve(rho_val, rhs),
            return_steps=True,
            off=off,
        )

        # ── Block 2: β | ρ, ω, α, y — conjugate normal ──
        # Evaluate X̃ = (I−ρ_new W)⁻¹X: Krylov basis when within safe radius,
        # direct sparsax solve otherwise.  Clamp ρ to avoid KLU failures.
        drho_new = rho_new - rho_basis
        _safe_dmax_beta = jnp.minimum(_krylov_dmax, _series_radius_jax(V_stack))
        _use_krylov_beta = jnp.abs(drho_new) <= _safe_dmax_beta
        _rho_new_clamped = jnp.clip(rho_new, -0.995, 0.995)
        Xtilde = jax.lax.cond(
            _use_krylov_beta,
            lambda _: _eval_U_from_basis_jax(V_stack, drho_new),
            lambda _: _solve(_rho_new_clamped, X_jax),
            operand=None,
        )

        reparam_beta = (_intercept_col >= 0) & (jnp.abs(rho_new) > 1e-8)
        scale_beta = 1.0 - rho_new

        Xtilde_rp = jnp.where(
            reparam_beta,
            Xtilde.at[:, _intercept_col].set(1.0),
            Xtilde,
        )
        V0_inv_rp_beta, mu0_rp_beta = reparam_prior_jax(
            V0_inv, mu0, _intercept_col, scale_beta, reparam_beta
        )

        kappa = 0.5 * (y_jax - alpha)
        log_alpha_val = jnp.log(alpha) - off

        Xt_omega = Xtilde_rp * omega[:, None]
        Sigma_beta_inv = Xt_omega.T @ Xtilde_rp
        Sigma_beta_inv = Sigma_beta_inv + V0_inv_rp_beta

        rhs = (
            Xtilde_rp.T @ (kappa + omega * log_alpha_val) + V0_inv_rp_beta @ mu0_rp_beta
        )

        Sigma_beta_inv_reg = Sigma_beta_inv + 1e-10 * jnp.eye(k)
        L_beta = jnp.linalg.cholesky(Sigma_beta_inv_reg)
        m_beta = cho_solve((L_beta, True), rhs)
        z_beta = jax.random.normal(key_beta, shape=(k,), dtype=jnp.float64)
        delta = solve_triangular(L_beta.T, z_beta, lower=False)
        beta_draw = m_beta + delta

        beta_new = jnp.where(
            reparam_beta,
            beta_draw.at[_intercept_col].set(beta_draw[_intercept_col] * scale_beta),
            beta_draw,
        )

        # ── Block 3: α | y, η — JAX slice sampling ──
        # The count's log mean, offset included.
        eta_new = Xtilde @ beta_new + off
        if not alpha_fixed:
            alpha_new = _sample_alpha_jax_reduced(
                eta_new, y_jax, alpha, alpha_sigma_jax, alpha_nu_jax, key_alpha
            )
        else:
            alpha_new = data["alpha_fixed"]

        new_state = {
            "beta": beta_new,
            "rho": rho_new,
            "alpha": alpha_new,
            "omega": omega,
            "V_stack": V_stack,
            "rho_basis": rho_basis,
        }
        # Return the fitted latent η = (I−ρ_new W)⁻¹Xβ_new so the runner can form
        # the pointwise NB log-likelihood on-device (reusing the sweep's solve),
        # instead of a post-hoc per-draw host-solve loop (which dwarfed the
        # sampling cost — 0.46 ms/draw).  The ρ slice's step-out counts drive
        # the runner's warmup width adaptation.
        return new_state, eta_new, (steps_left, steps_right)

    return gibbs_step


def _reduced_data(y, X, sparse_arrays, priors, krylov_dmax, offset=None):
    """The reduced-form step's ``data``: every data-dependent array and scalar."""
    import jax.numpy as jnp

    k = X.shape[1]
    V0_inv, mu0 = prior_precision_and_mean(
        priors.beta_mu, priors.beta_sigma, k, getattr(priors, "beta_cov", None)
    )
    alpha_fixed = getattr(priors, "alpha_fixed", None)
    return {
        "y": jnp.asarray(y, dtype=jnp.float64),
        "X": jnp.asarray(X, dtype=jnp.float64),
        "V0_inv": V0_inv,
        "mu0": mu0,
        "rho_lower": jnp.float64(priors.rho_lower),
        "rho_upper": jnp.float64(priors.rho_upper),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "alpha_nu": jnp.float64(priors.alpha_nu),
        "alpha_fixed": jnp.float64(alpha_fixed if alpha_fixed is not None else 1.0),
        "krylov_dmax": jnp.float64(krylov_dmax),
        "sparse": sparse_arrays,
        "off": jnp.asarray(
            np.zeros(X.shape[0]) if offset is None else offset, dtype=jnp.float64
        ),
    }


def _sample_alpha_jax_reduced(eta, y_jax, alpha_current, alpha_sigma, alpha_nu, key):
    """Sample α using JAX-compiled slice sampling for the reduced form.

    Parameters
    ----------
    eta : jax.numpy.ndarray
        Current latent index (n,).
    y_jax : jax.numpy.ndarray
        Integer response vector.
    alpha_current : jax.numpy.ndarray
        Current α value (scalar).
    alpha_sigma : jax.numpy.ndarray
        Prior scale for α (Half-Student-t).
    alpha_nu : jax.numpy.ndarray
        Half-Student-t degrees of freedom for α.
    key : jax.random.PRNGKey
        JAX random key.

    Returns
    -------
    jax.numpy.ndarray
        New α value (scalar JAX array).
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln as jax_gammaln

    log_alpha = jnp.log(alpha_current)

    def log_density(log_a):
        """Log-density on the log(α) scale."""
        a = jnp.exp(log_a)
        mu = jnp.exp(eta)
        # NB log-likelihood
        log_lik = (
            jax_gammaln(y_jax + a)
            - jax_gammaln(a)
            + y_jax * jnp.log(jnp.maximum(mu / (mu + a), 1e-300))
            + a * jnp.log(jnp.maximum(a / (mu + a), 1e-300))
        )
        total_log_lik = jnp.sum(log_lik)
        # Half-Student-t prior on α
        log_prior = (
            -0.5
            * (alpha_nu + 1.0)
            * jnp.log1p((a * a) / (alpha_nu * alpha_sigma * alpha_sigma))
        )
        # Jacobian: d(α)/d(log α) = α, so log|J| = log(α) = log_a
        return log_a + total_log_lik + log_prior

    # Log-density at current point
    log_y0 = log_density(log_alpha)

    # Draw vertical level
    key, subkey = jax.random.split(key)
    log_u = log_y0 + jnp.log(jax.random.uniform(subkey, dtype=jnp.float64))

    # Slice bounds
    w = jnp.float64(1.0)
    lower_bound = jnp.float64(-4.0)
    upper_bound = jnp.float64(4.0)

    # Stepping out
    key, subkey = jax.random.split(key)
    u_rand = jax.random.uniform(subkey, dtype=jnp.float64)
    L = jnp.maximum(log_alpha - u_rand * w, lower_bound)
    R = jnp.minimum(L + w, upper_bound)

    # Step out left
    def step_out_left(carry):
        L_val, _ = carry
        L_new = jnp.maximum(L_val - w, lower_bound)
        return (L_new, jnp.float64(0.0))

    def should_step_left(carry):
        L_val, _ = carry
        return (L_val > lower_bound) & (log_density(L_val) > log_u)

    L_final, _ = jax.lax.while_loop(
        should_step_left, step_out_left, (L, jnp.float64(0.0))
    )

    # Step out right
    def step_out_right(carry):
        R_val, _ = carry
        R_new = jnp.minimum(R_val + w, upper_bound)
        return (R_new, jnp.float64(0.0))

    def should_step_right(carry):
        R_val, _ = carry
        return (R_val < upper_bound) & (log_density(R_val) > log_u)

    R_final, _ = jax.lax.while_loop(
        should_step_right, step_out_right, (R, jnp.float64(0.0))
    )

    # Shrinkage
    def shrink_while_cond(carry):
        _, _, _, _, done = carry
        return ~done

    def shrink_while_body(carry):
        L_val, R_val, key_val, x_best, _ = carry
        key_val, subkey = jax.random.split(key_val)
        x_new = L_val + jax.random.uniform(subkey, dtype=jnp.float64) * (R_val - L_val)
        log_dens_new = log_density(x_new)
        accepted = log_dens_new > log_u
        L_new = jnp.where(x_new < log_alpha, x_new, L_val)
        R_new = jnp.where(x_new >= log_alpha, x_new, R_val)
        collapsed = (R_new - L_new) < 1e-15
        done = accepted | collapsed
        x_best = jnp.where(accepted, x_new, x_best)
        return (L_new, R_new, key_val, x_best, done)

    _, _, _, log_alpha_new, _ = jax.lax.while_loop(
        shrink_while_cond,
        shrink_while_body,
        (L_final, R_final, key, log_alpha, jnp.bool_(False)),
    )

    return jnp.exp(log_alpha_new)


# ---------------------------------------------------------------------------
# Chain runner
# ---------------------------------------------------------------------------


def run_chains_jax_reduced(
    y: np.ndarray,
    X: np.ndarray,
    W_sparse,
    priors,
    inits: list,
    draws: int,
    tune: int,
    thin: int = 1,
    jax_seeds: list[int] | None = None,
    progressbar: bool = True,
    intercept_col: int = 0,
    krylov_degree: int = 8,
    krylov_dmax: float = 0.15,
    slice_width: float = 0.2,
    krylov_reuse: bool = True,
    store_log_lik=True,
    offset=None,
) -> list[dict]:
    """Run multiple reduced-form SAR-NB Gibbs chains using JAX.  ``offset``
    is added to the log mean outside the filter.

    Chains run in parallel, one thread per chain, each an ordinary ``jax.jit``
    program (see :func:`..._utils._jax_utils.run_chains_chunked`).  PG draws
    are exact for any h (see :func:`..._utils._jax_utils.make_pg_draw`).

    Parameters
    ----------
    y : ndarray, shape (n,)
    X : ndarray, shape (n, k)
    W_sparse : scipy.sparse matrix
    priors : ReducedGibbsPriors
    inits : list of ReducedGibbsState
    draws, tune : int
    thin : int, default 1
    jax_seeds : list of int, optional
    progressbar : bool, default True
    intercept_col : int, default 0
    krylov_degree : int, default 8
    krylov_dmax : float, default 0.15
    slice_width : float, default 0.2
        Initial stepping-out width for the ρ slice sampler.  Each chain adapts
        it during warmup by the NumPy path's rule
        (:func:`.._utils._jax_slice.adapt_slice_width`) and keeps it fixed for
        the draws.

    Returns
    -------
    list of dict
        One dict per chain with keys ``rho``, ``beta``, ``alpha``,
        ``log_lik``.
    """
    import jax
    import jax.numpy as jnp

    ensure_x64()

    chains = len(inits)
    n, k = X.shape

    sparse_ctx = _build_sparse_ctx(W_sparse, n)
    lu_solve, sparse_arrays = _sparse_solve_parts(sparse_ctx)
    data = _reduced_data(y, X, sparse_arrays, priors, krylov_dmax, offset)

    # sparsax's LU factor cache must hold at least one factor per chain (each
    # chain has its own ρ) for the Krylov basis to reuse the factorization
    # across its m+1 solves; size generously to also cover the separate ρ_new
    # (X̃) solve and occasional slice fallbacks per sweep.
    from .._utils._sparsax_lu import set_sparsax_lu_cache_size

    set_sparsax_lu_cache_size(max(32, 6 * chains))

    slice_width_jax = jnp.float64(slice_width)

    if jax_seeds is None:
        jax_seeds = list(range(chains))

    from .._utils._jax_slice import adapt_slice_width
    from .._utils._jax_utils import cached_sweep, run_chains_chunked

    # One step and sweep per structure: a refit, or new data of the same
    # shape, reuses the compiled program (see run_chains_chunked).
    alpha_fixed = getattr(priors, "alpha_fixed", None) is not None
    static = (n, k, intercept_col, krylov_degree, krylov_reuse, alpha_fixed, lu_solve)

    def _build():
        gibbs_step = _make_reduced_gibbs_step(
            n,
            k,
            lu_solve=lu_solve,
            intercept_col=intercept_col,
            krylov_degree=krylov_degree,
            krylov_reuse=krylov_reuse,
            alpha_fixed=alpha_fixed,
        )

        def _sweep(st, key, tuning, data):
            width = st["slice_width"]
            core = {name: value for name, value in st.items() if name != "slice_width"}
            core, eta, (steps_left, steps_right) = gibbs_step(core, key, width, data)
            width = adapt_slice_width(width, steps_left, steps_right, tuning)
            trace = (core["rho"], core["beta"], core["alpha"])
            if store_log_lik:  # η is traced only to build the log-likelihood
                trace += (eta,)
            return dict(core, slice_width=width), trace

        return _sweep

    _sweep = cached_sweep(("sar_negbin_reduced", *static, bool(store_log_lik)), _build)

    # V_stack and rho_basis start at zero — the first sweep always rebuilds the
    # basis because |rho_init - 0| > reuse_threshold.
    _V_init = jnp.zeros((krylov_degree + 1, n, k), dtype=jnp.float64)
    states = [
        {
            "beta": jnp.asarray(i.beta, dtype=jnp.float64),
            "rho": jnp.float64(float(i.rho)),
            "alpha": jnp.float64(float(i.alpha)),
            "omega": jnp.asarray(i.omega, dtype=jnp.float64),
            "V_stack": _V_init,
            # No basis yet: the first sweep builds one.
            "rho_basis": jnp.float64(jnp.inf),
            "slice_width": slice_width_jax,
        }
        for i in inits
    ]
    warm_keys = [jax.random.PRNGKey(int(s)) for s in jax_seeds]
    draw_keys = [jax.random.fold_in(jax.random.PRNGKey(int(s)), 1) for s in jax_seeds]

    _, traces = run_chains_chunked(
        _sweep,
        states,
        warm_keys,
        draw_keys,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="sar_negbin",
        consts=data,
    )

    rho_all, beta_all, alpha_all = traces[:3]
    eta_all = traces[3] if store_log_lik else None

    # Pointwise NB log-likelihood from the fitted η collected during sampling —
    # no post-hoc solves (matching how the NumPy path reuses its sweep η).
    from scipy.special import gammaln

    sl = slice(None, None, thin) if thin > 1 else slice(None)
    y_np = np.asarray(y, dtype=np.float64)
    chain_results = []
    for c in range(chains):
        alpha_samples = alpha_all[c, sl]
        log_lik = None
        if store_log_lik:
            eta_c = eta_all[c, sl]  # (n_keep, n)
            mu = np.exp(np.clip(eta_c, -30.0, 30.0))
            a = alpha_samples[:, None]
            log_lik = (
                gammaln(y_np + a)
                - gammaln(a)
                - gammaln(y_np + 1.0)
                + y_np * np.log(np.maximum(mu / (mu + a), 1e-300))
                + a * np.log(np.maximum(a / (mu + a), 1e-300))
            )
        chain_results.append(
            {
                "rho": rho_all[c, sl],
                "beta": beta_all[c, sl],
                "alpha": alpha_samples,
                "log_lik": log_lik,
            }
        )

    return chain_results
