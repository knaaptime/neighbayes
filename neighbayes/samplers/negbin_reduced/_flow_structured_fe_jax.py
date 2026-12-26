r"""JAX port of the structured separable flow equation with pair and period effects.

The twin of :class:`._flow_structured_fe.StructuredEquation` (read it first).
:func:`flow_equation` turns one equation's design and priors into ``(spec,
data)``; :func:`update` is its Gibbs update, one function per step.  The
two-part flow samplers (:mod:`neighbayes.samplers.zinb`,
:mod:`neighbayes.samplers.hurdle`) run it inside their compiled sweeps.

Every kernel takes ``spec``, which fixes the compiled program, and ``d``, the
equation's arrays, so no program closes over a particular ``W``.  An equation's
state is a dict: ``beta``, ``tau``, ``C`` (the working pair effects ``C̃``),
``rho_d``, ``rho_o``, ``s_pair`` (their sd), ``eta``, the slice widths and
``cg_resid``.  Per-period terms run under ``lax.scan``/``lax.map``, so
temporaries stay ``O(k n²)``.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.scipy.linalg import solve_triangular

from ..._logdet import fit_key, jax_evaluator
from .._utils._beta_prior import beta_prior_precision
from .._utils._jax_draws import effects_sd_draw, gaussian_draw
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import build_w_bcoo
from .._utils._slice import start_inside
from .._utils._sparsax_lu import bind_sar_solve, sar_lu
from ._flow_structured import FlowDesignStructure

#: Relative residual of the pair-effect CG solve (see ``_flow_structured_fe``).
_CG_TOL = 1e-10
_CG_MAXITER = 20_000
#: A run warns when a CG solve stopped above this relative residual.
_CG_WARN = 1e-8


@dataclass(frozen=True)
class EquationSpec:
    """What an equation's kernels are specialized to."""

    n: int
    T: int
    k: int
    cheap: tuple[int, ...]  # the rank-one columns
    full: tuple[int, ...]  # the full-rank columns
    n_tau: int  # period effects, on the last n_tau periods
    has_pairs: bool
    learn_sd: bool
    lu_solve: Callable
    logdet_kind: str | None
    #: The columns constant over periods, each with where its filtered values
    #: are: ``(u, v)`` for the rank-one ``A_u B_vᵀ``, ``(f,)`` for a full one.
    invariant: tuple[tuple[int, tuple[int, ...]], ...]

    @property
    def order(self) -> np.ndarray:
        """The columns as :func:`_period_columns` stacks them."""
        return np.array(self.cheap + self.full, dtype=np.int32)


def _invariant_columns(struct: FlowDesignStructure):
    """``(invariant, Z)``: :attr:`EquationSpec.invariant` and the columns, unfiltered."""
    found, Z = [], []
    for j, col in enumerate(struct.cheap_cols):
        u, v = struct.u_idx[:, j], struct.v_idx[:, j]
        if np.all(u == u[0]) and np.all(v == v[0]):
            found.append((int(col), (int(u[0]), int(v[0]))))
            Z.append(np.outer(struct.U[:, u[0]], struct.V[:, v[0]]))
    for j, col in enumerate(struct.full_cols):
        f = struct.f_idx[:, j]
        if np.all(f == f[0]):
            found.append((int(col), (int(f[0]),)))
            Z.append(np.asarray(struct.F[f[0]], dtype=np.float64))
    return tuple(found), np.stack(Z) if Z else np.zeros((0, struct.n, struct.n))


def flow_equation(
    W_csc, struct: FlowDesignStructure, beta_mu, beta_cov, *, rho_bounds,
    pair_effects=None, period_effects=None,
) -> tuple[EquationSpec, dict]:  # fmt: skip
    """One separable flow equation, as ``(spec, data)``.

    The arguments are :class:`._flow_structured_fe.StructuredEquation`'s.
    """
    n, T, k = struct.n, struct.T, struct.k
    mu0, P0, _ = beta_prior_precision(beta_mu, None, beta_cov, k)
    mu_tau, s_tau, n_tau = period_effects if period_effects is not None else (0, 1, 0)
    lu_solve, sar = sar_lu(W_csc)
    data = {
        "sar": sar,
        "F": jnp.asarray(np.stack(struct.F)) if struct.F else jnp.zeros((0, n, n)),
        "U": jnp.asarray(struct.U),
        "V": jnp.asarray(struct.V),
        "ui": jnp.asarray(struct.u_idx, dtype=jnp.int32),  # (T, k_c)
        "vi": jnp.asarray(struct.v_idx, dtype=jnp.int32),
        "f_idx": jnp.asarray(struct.f_idx, dtype=jnp.int32),  # (T, k_e)
        "mu0": jnp.asarray(mu0),
        "P0": jnp.asarray(P0),
        "rho_lo": jnp.float64(rho_bounds[0]),
        "rho_hi": jnp.float64(rho_bounds[1]),
        "mu_tau": jnp.float64(mu_tau),
        "s_tau": jnp.float64(s_tau),
    }
    kind, invariant, sd_scale = None, (), None
    if pair_effects is not None:
        # A third element learns the effects' sd, under a half-t(3, scale) prior.
        m_pair, s_pair, sd_scale = (*pair_effects, None)[:3]
        W = sp.csr_matrix(W_csc, dtype=np.float64)
        logdet = fit_key(W, None, *rho_bounds)
        kind = logdet.kind
        W_bcoo, Wt_bcoo = build_w_bcoo(W)
        invariant, Z = _invariant_columns(struct)
        data |= {
            "m_pair": jnp.float64(m_pair),
            "s_pair": jnp.float64(s_pair),
            "sd_scale": jnp.float64(1.0 if sd_scale is None else sd_scale),
            "W": W_bcoo,
            "Wt": Wt_bcoo,
            "w_diag": jnp.asarray(W.diagonal()),
            "w_colsq": jnp.asarray(np.asarray(W.multiply(W).sum(axis=0)).ravel()),
            "logdet": logdet.jax_params(),
            "Z": jnp.asarray(Z),
        }
    spec = EquationSpec(
        n=n,
        T=T,
        k=k,
        cheap=tuple(int(c) for c in struct.cheap_cols),
        full=tuple(int(c) for c in struct.full_cols),
        n_tau=int(n_tau),
        has_pairs=pair_effects is not None,
        learn_sd=sd_scale is not None,
        lu_solve=lu_solve,
        logdet_kind=kind,
        invariant=invariant,
    )
    return spec, data


def start_state(spec: EquationSpec, d, beta, C, rho_d, rho_o) -> dict:
    """An equation's starting state, the period effects at their prior mean."""
    bounds = float(d["rho_lo"]), float(d["rho_hi"])
    eq = {
        "beta": jnp.asarray(beta, dtype=jnp.float64),
        "tau": jnp.full(spec.n_tau, d["mu_tau"]),
        "C": jnp.asarray(C, dtype=jnp.float64),
        "rho_d": jnp.float64(start_inside(rho_d, *bounds)),
        "rho_o": jnp.float64(start_inside(rho_o, *bounds)),
        "s_pair": d["s_pair"] if spec.has_pairs else jnp.float64(1.0),
        "widths": (jnp.float64(0.4),) * 2,  # centered, for ρ_d and ρ_o
        "widths_nc": (jnp.float64(0.4),) * 2,  # non-centered
        "cg_resid": jnp.float64(0.0),  # the largest so far
    }
    return eq | {"eta": _state_mean(spec, d, eq)}


@functools.partial(jax.jit, static_argnums=0)
def _state_mean(spec, d, eq):
    design = _design_at(spec, d, eq)
    return _mean(spec, d, design, eq["beta"], eq["tau"], eq["C"])


def warn_unconverged_cg(residuals) -> None:
    """Warn on the host when any chain's pair-effect CG stopped short."""
    worst = max((float(r) for r in residuals), default=0.0)
    if worst > _CG_WARN:
        warnings.warn(
            f"The pair-effect conjugate-gradient solve stopped at a relative "
            f"residual of {worst:.1e} (tolerance {_CG_TOL:.0e}, at most "
            f"{_CG_MAXITER} iterations); those draws of the pair effects are "
            "approximate.",
            RuntimeWarning,
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# The filter ``A X = L_o X L_dᵀ``
# ---------------------------------------------------------------------------


def solve_left(solve, rho, stack, extra):
    """``L⁻¹ S_i`` for every ``n × n`` slice of ``stack``, and ``L⁻¹ extra``."""
    m, n = stack.shape[0], extra.shape[0]
    rhs = jnp.concatenate([stack.transpose(1, 0, 2).reshape(n, m * n), extra], axis=1)
    out = solve(rho, rhs)
    return out[:, : m * n].reshape(n, m, n).transpose(1, 0, 2), out[:, m * n :]


def solve_right(solve, rho, stack, extra):
    """``S_i L⁻ᵀ`` for every slice of ``stack``, and ``L⁻¹ extra``."""
    m, n = stack.shape[0], extra.shape[0]
    rhs = jnp.concatenate([stack.transpose(2, 0, 1).reshape(n, m * n), extra], axis=1)
    out = solve(rho, rhs)
    return out[:, : m * n].reshape(n, m, n).transpose(1, 2, 0), out[:, m * n :]


def filter_design(solve, rho_d, rho_o, F, U, V):
    """``(L_o⁻¹ F_i L_d⁻ᵀ, L_o⁻¹U, L_d⁻¹V)``: a design's pieces, filtered."""
    half, A = solve_left(solve, rho_o, F, U)
    full, B = solve_right(solve, rho_d, half, V)
    return full, A, B


def _solver(spec, d):
    return bind_sar_solve(spec.lu_solve, d["sar"])


def _design_at(spec, d, eq):
    """The design filtered at the state's ρ."""
    solve = _solver(spec, d)
    return filter_design(solve, eq["rho_d"], eq["rho_o"], d["F"], d["U"], d["V"])


def _apply_filter(d, X, rho_d, rho_o, transpose=False):
    """``A X = L_o X L_dᵀ`` (``Aᵀ X = L_oᵀ X L_d``) for an ``n × n`` ``X``."""
    W, Wt = (d["Wt"], d["W"]) if transpose else (d["W"], d["Wt"])
    Y = X - rho_o * (W @ X)
    return Y - rho_d * (Y @ Wt)


def effects_of(d, eq):
    """The pair effects ``C = A C̃`` of an equation's state."""
    return _apply_filter(d, eq["C"], eq["rho_d"], eq["rho_o"])


def level_vector(spec, d, eq):
    """The filtered constant column, ``A⁻¹1 = (L_o⁻¹1)(L_d⁻¹1)ᵀ``."""
    solve, ones = _solver(spec, d), jnp.ones((spec.n, 1))
    return jnp.outer(solve(eq["rho_o"], ones)[:, 0], solve(eq["rho_d"], ones)[:, 0])


# ---------------------------------------------------------------------------
# The linear predictor and the moments of the working data
# ---------------------------------------------------------------------------


def _period_columns(d, design, t):
    """Period ``t``'s filtered columns, ``(k, n, n)`` in ``spec.order``."""
    full, A, B = design
    cheap = A[:, d["ui"][t]].T[:, :, None] * B[:, d["vi"][t]].T[:, None, :]
    return jnp.concatenate([cheap, full[d["f_idx"][t]]])


def _period_levels(spec, tau):
    """The period effects on all ``T`` periods, 0 where there is none."""
    return jnp.concatenate([jnp.zeros(spec.T - spec.n_tau), tau])


def _mean(spec, d, design, beta, tau, C):
    """``η_t = A⁻¹X_tβ + τ_t + C̃``, ``(T, n, n)``."""
    full, A, B = design
    b_full = beta[np.array(spec.full, dtype=np.int32)]
    b_cheap = beta[np.array(spec.cheap, dtype=np.int32)]
    levels = _period_levels(spec, tau)

    def period(t):
        e = jnp.tensordot(b_full, full[d["f_idx"][t]], axes=1)
        e = e + (A[:, d["ui"][t]] * b_cheap) @ B[:, d["vi"][t]].T
        return e + levels[t] + C

    return jax.lax.map(period, jnp.arange(spec.T))


def _moments(spec, d, columns, R, Om, mu=None):
    r"""``(M, v, quad)`` of the working residual ``R`` over ``[β, τ]``.

    ``columns(t)`` is period ``t``'s ``(k, n, n)`` columns, whose coefficients
    ``mu`` are taken off ``R`` first.  ``M`` includes the prior precision, and
    ``quad = Σ Ω R²``.  See ``_gram_block`` of :mod:`._flow_structured_fe`.
    """
    k, late = spec.k, slice(spec.T - spec.n_tau, None)

    def add_period(carry, t):
        M, v, quad = carry
        C, r = columns(t), R[t]
        if mu is not None:
            r = r - jnp.tensordot(mu, C, axes=1)
        Om_r, Om_C = Om[t] * r, Om[t] * C
        M = M + jnp.tensordot(Om_C, C, axes=([1, 2], [1, 2]))
        v = v + jnp.tensordot(Om_C, r, axes=2)
        level = (Om_C.sum(axis=(1, 2)), Om[t].sum(), Om_r.sum())
        return (M, v, quad + jnp.sum(Om_r * r)), level

    zero = (jnp.zeros((k, k)), jnp.zeros(k), jnp.float64(0.0))
    (M, v, quad), (cross, weight, total) = jax.lax.scan(
        add_period, zero, jnp.arange(spec.T)
    )
    order, cross = spec.order, cross[late]
    M = M + d["P0"][order][:, order]
    M_tau = jnp.diag(weight[late] + 1.0 / d["s_tau"] ** 2)
    M = jnp.block([[M, cross.T], [cross, M_tau]])
    return M, jnp.concatenate([v, total[late]]), quad


def _collapsed_log_density(spec, d, design, R, Om):
    """``log p`` of the working response ``R`` with ``β`` and ``τ`` integrated out."""
    R = R - _period_levels(spec, jnp.full(spec.n_tau, d["mu_tau"]))[:, None, None]
    columns = functools.partial(_period_columns, d, design)
    M, v, quad = _moments(spec, d, columns, R, Om, mu=d["mu0"][spec.order])
    L = jnp.linalg.cholesky(M)
    w = solve_triangular(L, v, lower=True)
    val = -jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * (quad - w @ w)
    return jnp.where(jnp.isfinite(val), val, -jnp.inf)


# ---------------------------------------------------------------------------
# The steps.  Each takes the equation's state ``eq`` and the working data: the
# precisions ``Om`` and responses ``Z``, both ``(T, n, n)``.
# ---------------------------------------------------------------------------


def _slice_rho(d, log_density, rho, width, key, tuning):
    """One slice draw of a spatial parameter, and its adapted width."""
    rho, _, left, right = jax_slice_sample_1d(
        log_density, rho, d["rho_lo"], d["rho_hi"], key=key, w=width, return_steps=True
    )
    return rho, adapt_slice_width(width, left, right, tuning)


def _rho_centered_step(spec, d, eq, Om, Z, k_d, k_o, tuning):
    """``ρ_d``, then ``ρ_o``, the working effects ``C̃`` held.

    Their prior ``n log|L_o||L_d| − ‖AC̃ − μ‖²/2σ²`` moves with ρ.
    """
    solve = _solver(spec, d)
    F, U, V, C = d["F"], d["U"], d["V"], eq["C"]
    rho_d, rho_o = eq["rho_d"], eq["rho_o"]
    w_d, w_o = eq["widths"]
    R = Z - C[None]

    def log_density(rho_d, rho_o, design):
        val = _collapsed_log_density(spec, d, design, R, Om)
        if spec.has_pairs:
            logdet = jax_evaluator(spec.logdet_kind)
            dev = _apply_filter(d, C, rho_d, rho_o) - d["m_pair"]
            both = logdet(rho_o, d["logdet"]) + logdet(rho_d, d["logdet"])
            val = val + (spec.n * both - 0.5 * jnp.sum(dev**2) / eq["s_pair"] ** 2)
        return val

    half, A = solve_left(solve, rho_o, F, U)

    def along_d(r):
        full, B = solve_right(solve, r, half, V)
        return log_density(r, rho_o, (full, A, B))

    rho_d, w_d = _slice_rho(d, along_d, rho_d, w_d, k_d, tuning)
    half_d, B = solve_right(solve, rho_d, F, V)

    def along_o(r):
        full, A = solve_left(solve, r, half_d, U)
        return log_density(rho_d, r, (full, A, B))

    rho_o, w_o = _slice_rho(d, along_o, rho_o, w_o, k_o, tuning)
    return eq | {"rho_d": rho_d, "rho_o": rho_o, "widths": (w_d, w_o)}


def _rho_noncentered_step(spec, d, eq, Om, Z, k_d, k_o, tuning):
    """``ρ_d``, then ``ρ_o``, the effects ``C`` held and ``C̃ = A(ρ)⁻¹C`` moving."""
    solve = _solver(spec, d)
    F, U, V = d["F"], d["U"], d["V"]
    rho_d, rho_o = eq["rho_d"], eq["rho_o"]
    w_d, w_o = eq["widths_nc"]
    C = effects_of(d, eq)

    half, A = solve_left(solve, rho_o, F, U)
    C_o = solve(rho_o, C)

    def along_d(r):
        full, B = solve_right(solve, r, half, V)
        moved = solve(r, C_o.T).T
        return _collapsed_log_density(spec, d, (full, A, B), Z - moved[None], Om)

    rho_d, w_d = _slice_rho(d, along_d, rho_d, w_d, k_d, tuning)
    half_d, B = solve_right(solve, rho_d, F, V)
    C_d = solve(rho_d, C.T).T

    def along_o(r):
        full, A = solve_left(solve, r, half_d, U)
        moved = solve(r, C_d)
        return _collapsed_log_density(spec, d, (full, A, B), Z - moved[None], Om)

    rho_o, w_o = _slice_rho(d, along_o, rho_o, w_o, k_o, tuning)
    return eq | {
        "rho_d": rho_d,
        "rho_o": rho_o,
        "C": solve(rho_d, solve(rho_o, C).T).T,
        "widths_nc": (w_d, w_o),
    }


def _coefficients_step(spec, d, eq, design, Om, Z, key):
    """``(β, τ)`` jointly, given ρ and the pair effects."""
    order = spec.order
    columns = functools.partial(_period_columns, d, design)
    M, h, _ = _moments(spec, d, columns, Z - eq["C"][None], Om)
    prior = (
        d["P0"][order][:, order] @ d["mu0"][order],
        jnp.full(spec.n_tau, d["mu_tau"] / d["s_tau"] ** 2),
    )
    theta = gaussian_draw(M, h + jnp.concatenate(prior), key)
    beta = jnp.zeros(spec.k).at[order].set(theta[: spec.k])
    return eq | {"beta": beta, "tau": theta[spec.k :]}


def _pair_effects_step(spec, d, eq, design, Om, Z, k_data, k_prior):
    """``C̃ | β, τ, ρ``, by perturbation-optimization.

    Conjugate gradients on ``P = Σ_t Ω_t + AᵀA/σ²`` with a perturbed right-hand
    side, from the last draw: exact to the solver's tolerance.
    """
    shape, sd = (spec.n, spec.n), eq["s_pair"]
    rho_d, rho_o = eq["rho_d"], eq["rho_o"]
    R = Z - _mean(spec, d, design, eq["beta"], eq["tau"], 0.0)
    D = Om.sum(axis=0)

    def At(X):
        return _apply_filter(d, X, rho_d, rho_o, transpose=True)

    def precision(X):
        return D * X + At(_apply_filter(d, X, rho_d, rho_o)) / sd**2

    def gram_diag(r):
        """``diag(LᵀL)`` for ``L = I − rW``."""
        return 1.0 - 2.0 * r * d["w_diag"] + r * r * d["w_colsq"]

    b = (
        jnp.sum(Om * R, axis=0)
        + At(jnp.full(shape, d["m_pair"])) / sd**2
        + jnp.sqrt(D) * jax.random.normal(k_data, shape, dtype=jnp.float64)
        + At(jax.random.normal(k_prior, shape, dtype=jnp.float64)) / sd
    )
    diag = D + jnp.outer(gram_diag(rho_o), gram_diag(rho_d)) / sd**2
    C, _ = jax.scipy.sparse.linalg.cg(
        precision, b, x0=eq["C"], tol=_CG_TOL, maxiter=_CG_MAXITER,
        M=lambda r: r / diag,
    )  # fmt: skip
    resid = jnp.linalg.norm(precision(C) - b) / jnp.linalg.norm(b)
    return eq | {"C": C, "cg_resid": jnp.maximum(eq["cg_resid"], resid)}


def _invariant_columns_step(spec, d, eq, design, key):
    """``(β_J + t, C − Z_J t)`` leaves η unchanged: ``t`` from the two priors."""
    full, A, B = design
    Z, P0, sd = d["Z"], d["P0"], eq["s_pair"]
    J = np.array([col for col, _ in spec.invariant], dtype=np.int32)
    filtered = jnp.stack(
        [
            full[at[0]] if len(at) == 1 else jnp.outer(A[:, at[0]], B[:, at[1]])
            for _, at in spec.invariant
        ]
    )
    P = P0[J][:, J] + jnp.tensordot(Z, Z, axes=([1, 2], [1, 2])) / sd**2
    dev = effects_of(d, eq) - d["m_pair"]
    h = -P0[J] @ (eq["beta"] - d["mu0"]) + jnp.tensordot(Z, dev, axes=2) / sd**2
    t = gaussian_draw(P, h, key)
    return eq | {
        "beta": eq["beta"].at[J].add(t),
        "C": eq["C"] - jnp.tensordot(t, filtered, axes=1),
    }


def _sd_log_prior(d, sd):
    """The half-t(3) prior of the pair effects' sd."""
    return -2.0 * jnp.log1p(sd * sd / (3.0 * d["sd_scale"] ** 2))


def _pair_sd_step(spec, d, eq, Om, Z, k_centered, k_noncentered):
    """The effects' sd: centered ``σ | C``, then non-centered ``σ | C/σ``."""
    ss = jnp.sum((effects_of(d, eq) - d["m_pair"]) ** 2)
    sd = effects_sd_draw(eq["s_pair"], ss, spec.n**2, d["sd_scale"], k_centered)

    mean = d["m_pair"] * level_vector(spec, d, eq)
    unit = (eq["C"] - mean) / sd
    rest = eq["eta"] - eq["C"]
    Om_unit = Om * unit[None]
    P = jnp.sum(Om_unit * unit[None])
    h = jnp.sum(Om_unit * (Z - rest - mean))

    def log_density(ls):
        sd = jnp.exp(ls)
        return -0.5 * P * sd * sd + h * sd + _sd_log_prior(d, sd) + ls

    ls, _ = jax_slice_sample_1d(
        log_density, jnp.log(sd), -10.0, 10.0, key=k_noncentered, w=0.5
    )
    sd = jnp.exp(ls)
    C = mean + sd * unit
    return eq | {"C": C, "eta": rest + C, "s_pair": sd}


def update(spec: EquationSpec, d, eq, Om, Z, key, tuning) -> dict:
    """One Gibbs update of the equation, from ``(T, n, n)`` working data."""
    keys = jax.random.split(key, 10)
    eq = _rho_centered_step(spec, d, eq, Om, Z, keys[0], keys[1], tuning)
    if spec.has_pairs:
        eq = _rho_noncentered_step(spec, d, eq, Om, Z, keys[2], keys[3], tuning)
    design = _design_at(spec, d, eq)
    eq = _coefficients_step(spec, d, eq, design, Om, Z, keys[4])
    if spec.has_pairs:
        eq = _pair_effects_step(spec, d, eq, design, Om, Z, keys[5], keys[6])
        if spec.invariant:
            eq = _invariant_columns_step(spec, d, eq, design, keys[7])
    eq = eq | {"eta": _mean(spec, d, design, eq["beta"], eq["tau"], eq["C"])}
    if spec.learn_sd:
        eq = _pair_sd_step(spec, d, eq, Om, Z, keys[8], keys[9])
    return eq


def exact_sd_move(spec: EquationSpec, d, eq, loglik, key) -> dict:
    """The effects' sd, non-centered, on the exact likelihood ``loglik(eta)``.

    ``(C̃ − μA⁻¹1)/σ`` is held.  Returns ``eq`` unless the sd is learned.  See
    :func:`.._utils._group_effects.exact_noncentered_sd`.
    """
    if not spec.learn_sd:
        return eq
    mean = d["m_pair"] * level_vector(spec, d, eq)
    unit = (eq["C"] - mean) / eq["s_pair"]
    rest = eq["eta"] - (eq["C"] - mean)[None]

    def log_density(ls):
        sd = jnp.exp(ls)
        val = loglik(rest + sd * unit[None]) + _sd_log_prior(d, sd) + ls
        return jnp.where(jnp.isfinite(val), val, -jnp.inf)

    ls, _ = jax_slice_sample_1d(
        log_density, jnp.log(eq["s_pair"]), -10.0, 10.0, key=key, w=0.3
    )
    sd = jnp.exp(ls)
    return eq | {"s_pair": sd, "C": mean + sd * unit, "eta": rest + sd * unit[None]}


# ---------------------------------------------------------------------------
# Running moments of effects too large to trace per draw
# ---------------------------------------------------------------------------


def no_moments(n: int) -> dict:
    """The empty running moments of an ``n × n`` array."""
    return {
        "count": jnp.float64(0.0),
        "mean": jnp.zeros((n, n)),
        "m2": jnp.zeros((n, n)),
    }


def add_to_moments(moments: dict, C, tuning) -> dict:
    """``moments`` with one more draw ``C``, unchanged in warmup (Welford)."""
    count = moments["count"] + jnp.where(tuning, 0.0, 1.0)
    delta = C - moments["mean"]
    mean = jnp.where(tuning, moments["mean"], moments["mean"] + delta / count)
    m2 = jnp.where(tuning, moments["m2"], moments["m2"] + delta * (C - mean))
    return {"count": count, "mean": mean, "m2": m2}


def mean_and_sd(moments: dict) -> tuple[np.ndarray, np.ndarray]:
    """The posterior mean and sd that running moments give."""
    count = max(float(moments["count"]) - 1.0, 1.0)
    return np.asarray(moments["mean"]), np.sqrt(np.asarray(moments["m2"]) / count)
