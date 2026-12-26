r"""JAX port of the structured separable hurdle flow sweep.

The same sweep as :mod:`._flow_structured` — binary half on every cell, count
half on the positive cells (truncation augmented), then the count level and
``log α`` jointly — compiled into one XLA program per chunk of sweeps and run
thread-per-chain through
:func:`~neighbayes.samplers._utils._jax_utils.run_chains_chunked`.  Each half
is a :func:`~..negbin_reduced._flow_structured_fe_jax.flow_equation`.

The joint level/α slice runs along the eigenvectors of the running
covariance of ``(level, log α)``, accumulated over the warmup sweeps and
frozen afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..._jax_dispatch import ensure_x64
from .._utils._jax_draws import dispersion_draw
from .._utils._jax_slice import jax_slice_sample_1d
from .._utils._jax_utils import cached_sweep, make_pg_draw, run_chains_chunked
from .._utils._sparsax_lu import set_sparsax_lu_cache_size
from ..negbin_reduced import _flow_structured_fe_jax as equation
from ..negbin_reduced._flow_structured import classify_flow_design
from . import _truncated_jax as truncated
from ._flow_structured import _const_col, _start_logits
from ._truncated import hurdle_loglik_pointwise


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``data``."""

    binary: equation.EquationSpec
    count: equation.EquationSpec
    alpha_fixed: bool
    level: str | None  # what carries the count's level: "beta", "tau" or "C"
    level_col: int | None  # the constant column, when it is "beta"
    keep_group_draws: bool
    store_eta: bool

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.count.T, self.count.n, self.count.n


# ---------------------------------------------------------------------------
# The two halves
# ---------------------------------------------------------------------------


def _binary_step(spec, d, st, k_omega, k_eq, k_sd, tuning):
    """The binary equation: Pólya–Gamma logit on every cell."""
    positive = d["pos"].astype(jnp.float64)
    eta = jnp.clip(st["binary"]["eta"], -30.0, 30.0)
    omega = make_pg_draw()(jnp.ones(eta.size), eta.ravel(), k_omega)
    omega = omega.reshape(spec.shape)
    eq = equation.update(
        spec.binary,
        d["binary"],
        st["binary"],
        omega,
        (positive - 0.5) / omega,
        k_eq,
        tuning,
    )

    def loglik(eta):
        return jnp.sum(positive * eta - jnp.logaddexp(0.0, eta))

    eq = equation.exact_sd_move(spec.binary, d["binary"], eq, loglik, k_sd)
    return st | {"binary": eq}


def _count_step(spec, d, st, k_omega, k_eq, k_sd, tuning):
    """The count equation: positive cells, truncation augmented; ``Ω = 0`` elsewhere."""
    y, pos, off, alpha = d["y"], d["pos"], d["off"], st["alpha"]
    omega, response = truncated.working_data(
        y.ravel(), (st["count"]["eta"] + off).ravel(), pos.ravel(), alpha, k_omega
    )
    response = response.reshape(spec.shape) - jnp.where(pos, off, 0.0)
    eq = equation.update(
        spec.count,
        d["count"],
        st["count"],
        omega.reshape(spec.shape),
        response,
        k_eq,
        tuning,
    )

    def loglik(eta):
        return truncated.loglik(y, eta + off, pos, alpha)

    eq = equation.exact_sd_move(spec.count, d["count"], eq, loglik, k_sd)
    return st | {"count": eq}


# ---------------------------------------------------------------------------
# The count level and α (:class:`._truncated.LevelAlphaMove`).  A shift ``t`` of
# the level's carrier moves the log means by ``t v``.
# ---------------------------------------------------------------------------


def _level_direction(spec, d, eq):
    """``v``: 1 for the period effects, the filtered constant column otherwise."""
    if spec.level == "tau":
        return jnp.ones(spec.shape[1:])
    v = equation.level_vector(spec.count, d["count"], eq)
    return v if spec.level == "C" else d["level_val"] * v


def _level_log_prior(spec, d, eq):
    """``t ↦`` the carrier's log prior after a shift by ``t``."""
    d = d["count"]
    if spec.level == "C":
        # Shifting C̃ by tA⁻¹1 moves the pair effects A C̃ by t.
        dev = equation.effects_of(d, eq) - d["m_pair"]
        return lambda t: -0.5 * jnp.sum((dev + t) ** 2) / eq["s_pair"] ** 2
    if spec.level == "tau":
        dev = eq["tau"] - d["mu_tau"]
        return lambda t: -0.5 * jnp.sum((dev + t) ** 2) / d["s_tau"] ** 2

    def log_prior(t):
        dev = (eq["beta"] - d["mu0"]).at[spec.level_col].add(t)
        return -0.5 * dev @ d["P0"] @ dev

    return log_prior


def _shift_level(spec, eq, t, v):
    if spec.level == "C":
        moved = {"C": eq["C"] + t * v}
    elif spec.level == "tau":
        moved = {"tau": eq["tau"] + t}
    else:
        moved = {"beta": eq["beta"].at[spec.level_col].add(t)}
    return eq | moved | {"eta": eq["eta"] + t * v[None]}


def _level_alpha_step(spec, d, st, key, tuning):
    """The count level and ``log α`` jointly, along their warmup eigenvectors."""
    eq, dirs, widths = st["count"], st["level_dirs"], st["level_widths"]
    nu, sigma = d["alpha_nu"], d["alpha_sigma"]
    v = _level_direction(spec, d, eq)
    log_prior = _level_log_prior(spec, d, eq)
    # Flat arrays, which the many evaluations below run over faster.
    y, pos, eta = d["y"].ravel(), d["pos"].ravel(), (eq["eta"] + d["off"]).ravel()
    v_flat = jnp.broadcast_to(v, spec.shape).ravel()

    def log_density(theta):
        t, log_a = theta
        a = jnp.exp(log_a)
        prior = -0.5 * (nu + 1.0) * jnp.log1p(a * a / (nu * sigma**2))
        ll = truncated.loglik(y, eta + t * v_flat, pos, a)
        val = ll + log_prior(t) + log_a + prior
        inside = (log_a > -10.0) & (log_a < 10.0)
        return jnp.where(inside & jnp.isfinite(val), val, -jnp.inf)

    theta = jnp.array([0.0, jnp.log(st["alpha"])])
    for j, k in enumerate(jax.random.split(key, 2)):
        along = dirs[:, j]
        s, _ = jax_slice_sample_1d(
            lambda s, theta=theta, along=along: log_density(theta + s * along),
            0.0,
            -1e3,
            1e3,
            key=k,
            w=widths[j],
        )
        theta = theta + s * along
    st = st | {
        "count": _shift_level(spec, eq, theta[0], v),
        "alpha": jnp.exp(theta[1]),
    }
    return _adapt_level(d, st, v, theta[1], tuning)


def _adapt_level(d, st, v, log_a, tuning):
    """Warmup: the running ``(level, log α)`` covariance and its eigenvectors."""
    eta, pos = st["count"]["eta"], d["pos"]
    v = jnp.broadcast_to(v[None], eta.shape)
    level = jnp.sum(jnp.where(pos, eta, 0.0)) / jnp.sum(jnp.where(pos, v, 0.0))
    x = jnp.array([level, log_a])
    count = st["level_n"] + jnp.where(tuning, 1.0, 0.0)
    delta = x - st["level_mean"]
    mean = jnp.where(tuning, st["level_mean"] + delta / count, st["level_mean"])
    m2 = jnp.where(tuning, st["level_m2"] + jnp.outer(delta, x - mean), st["level_m2"])
    cov = m2 / jnp.maximum(count - 1.0, 1.0) + 1e-10 * jnp.eye(2)
    lam, vectors = jnp.linalg.eigh(cov)
    refresh = tuning & (count > 20.0)
    widths = 2.0 * jnp.sqrt(jnp.maximum(lam, 1e-12))
    return st | {
        "level_n": count,
        "level_mean": mean,
        "level_m2": m2,
        "level_dirs": jnp.where(refresh, vectors, st["level_dirs"]),
        "level_widths": jnp.where(refresh, widths, st["level_widths"]),
    }


def _alpha_step(d, st, key):
    """``α`` alone, when nothing carries the count's level."""
    eta = st["count"]["eta"] + d["off"]
    alpha = dispersion_draw(
        lambda log_a: truncated.loglik(d["y"], eta, d["pos"], jnp.exp(log_a)),
        st["alpha"],
        d["alpha_sigma"],
        d["alpha_nu"],
        key,
    )
    return st | {"alpha": alpha}


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

#: Each half's names: the spec and state key, the prefix of its effects' draws
#: and the suffix of its parameters'.
_HALVES = (("binary", "sel_", "_zero"), ("count", "", ""))


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, data) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        k_pb, k_b, k_tc, k_c, k_lv, k_sb, k_sc = jax.random.split(key, 7)
        st = _binary_step(spec, d, st, k_pb, k_b, k_sb, tuning)
        st = _count_step(spec, d, st, k_tc, k_c, k_sc, tuning)
        if not spec.alpha_fixed:
            if spec.level is None:
                st = _alpha_step(d, st, k_lv)
            else:
                st = _level_alpha_step(spec, d, st, k_lv, tuning)

        draws = {"alpha": st["alpha"]}
        for half, effects_prefix, suffix in _HALVES:
            eq, eq_spec = st[half], getattr(spec, half)
            draws |= {
                f"rho_d{suffix}": eq["rho_d"],
                f"rho_o{suffix}": eq["rho_o"],
                f"beta{suffix}": eq["beta"],
                f"{effects_prefix}time_effect": eq["tau"],
            }
            if eq_spec.learn_sd:
                draws[f"{effects_prefix}group_sd"] = eq["s_pair"]
            if eq_spec.has_pairs:
                effects = equation.effects_of(d[half], eq)
                if spec.keep_group_draws:
                    draws[f"{effects_prefix}group_effect"] = effects.ravel()
                else:
                    at = f"{half}_moments"
                    st = st | {at: equation.add_to_moments(st[at], effects, tuning)}
        if spec.store_eta:
            draws["eta_binary"] = st["binary"]["eta"]
            draws["eta_count"] = st["count"]["eta"] + d["off"]
        return st, draws

    return sweep


def _spec_and_data(
    y, X, Z, W_csc, W_zero_csc, n, T, priors, *, pair_effects, period_effects,
    sel_pair_effects, sel_period_effects, keep_group_draws, store_eta, offset,
) -> tuple[Spec, dict]:  # fmt: skip
    """The sweep's static settings and the arrays it reads."""
    binary, binary_data = equation.flow_equation(
        W_zero_csc,
        classify_flow_design(Z, n, T),
        priors.gamma_mu,
        priors.gamma_sigma,
        rho_bounds=priors.lam_bounds,
        pair_effects=sel_pair_effects,
        period_effects=sel_period_effects,
        beta_cov=getattr(priors, "gamma_cov", None),
    )
    count, count_data = equation.flow_equation(
        W_csc,
        classify_flow_design(X, n, T),
        priors.beta_mu,
        priors.beta_sigma,
        rho_bounds=priors.rho_bounds,
        pair_effects=pair_effects,
        period_effects=period_effects,
        beta_cov=getattr(priors, "beta_cov", None),
    )
    level_col, level_val = _const_col(X)
    # The intercept first: shifting pooled pair effects would move their mean
    # off the prior's, which is what their sd is estimated from.
    if level_col is not None:
        level = "beta"
    elif count.n_tau == T:
        level = "tau"
    else:
        level = "C" if count.has_pairs else None
    shape = (T, n, n)
    data = {
        "y": jnp.asarray(y.reshape(shape)),
        "pos": jnp.asarray(y.reshape(shape) > 0),
        # Adds to the count's log mean after its filter.
        "off": jnp.asarray(
            np.zeros(shape) if offset is None else np.reshape(offset, shape),
            dtype=jnp.float64,
        ),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "alpha_nu": jnp.float64(priors.alpha_nu),
        "level_val": jnp.float64(level_val),
        "binary": binary_data,
        "count": count_data,
    }
    spec = Spec(
        binary=binary,
        count=count,
        alpha_fixed=priors.alpha_fixed is not None,
        level=level,
        level_col=level_col,
        keep_group_draws=bool(keep_group_draws),
        store_eta=bool(store_eta),
    )
    return spec, data


def _start_states(spec, d, y, X, Z, offset, alpha_fixed, seeds, slice_width) -> list:
    """Jittered starts from least squares on each half's crude working response."""
    T, n, _ = shape = spec.shape
    pos = y > 0
    g0, C_binary = _start_logits(pos, n, T, Z, spec.binary.has_pairs)
    rows = pos if pos.sum() > X.shape[1] else np.ones(y.size, bool)
    target = np.log(y + 0.5) - (0.0 if offset is None else np.ravel(offset))
    b0 = np.linalg.lstsq(X[rows], target[rows], rcond=None)[0]
    C_count = None
    if spec.count.has_pairs:
        Y, P = y.reshape(shape), pos.reshape(shape)
        seen = P.sum(axis=0)
        mean = np.where(seen > 0, (Y * P).sum(axis=0) / np.maximum(seen, 1), 1.0)
        C_count = np.log(mean) - np.log(y[pos].mean())

    def start(seed):
        rng = np.random.default_rng(int(seed))
        st = {
            "alpha": jnp.float64(1.0 if alpha_fixed is None else alpha_fixed),
            "level_n": jnp.float64(0.0),
            "level_mean": jnp.zeros(2),
            "level_m2": jnp.zeros((2, 2)),
            "level_dirs": jnp.eye(2),
            "level_widths": jnp.full(2, 0.5),
        }
        for half, beta, C in (("binary", g0, C_binary), ("count", b0, C_count)):
            eq_spec = getattr(spec, half)
            beta = beta + rng.normal(0.0, 0.1, size=beta.size)
            rho = rng.uniform(-0.1, 0.1, size=2)
            C = np.zeros((n, n)) if C is None else C
            st[half] = equation.start_state(
                eq_spec, d[half], beta, C, *rho, slice_width
            )
            if eq_spec.has_pairs and not spec.keep_group_draws:
                st[f"{half}_moments"] = equation.no_moments(n)
        return st

    return [start(seed) for seed in seeds]


def run_chains_jax_hurdle_flow_structured(
    y,
    X,
    Z,
    W_csc,
    W_zero_csc,
    n: int,
    T: int,
    priors,
    draws: int,
    tune: int,
    *,
    pair_effects=None,
    period_effects=None,
    sel_pair_effects=None,
    sel_period_effects=None,
    keep_group_draws: bool = True,
    jax_seeds,
    slice_width: float = 0.4,
    store_log_lik: bool = False,
    progressbar=False,
    offset=None,
):
    """Run the structured separable hurdle flow sampler on JAX, one dict per chain.

    ``offset`` (stacked like ``y``) adds to the count part's log mean after its
    filter.  The keys are those of
    :func:`~neighbayes.samplers.hurdle._flow_structured.run_chain_hurdle_flow_structured`.
    """
    ensure_x64()
    set_sparsax_lu_cache_size(max(32, 16 * len(jax_seeds)))
    y = np.asarray(y, dtype=np.float64)
    X, Z = np.asarray(X, dtype=np.float64), np.asarray(Z, dtype=np.float64)
    spec, data = _spec_and_data(
        y, X, Z, W_csc, W_zero_csc, n, T, priors, pair_effects=pair_effects,
        period_effects=period_effects, sel_pair_effects=sel_pair_effects,
        sel_period_effects=sel_period_effects, keep_group_draws=keep_group_draws,
        store_eta=store_log_lik, offset=offset,
    )  # fmt: skip
    final, traces = run_chains_chunked(
        cached_sweep(("hurdle_flow", spec), lambda: _make_sweep(spec)),
        _start_states(
            spec, data, y, X, Z, offset, priors.alpha_fixed, jax_seeds, slice_width
        ),
        jax_seeds,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="hurdle_flow",
        consts=data,
    )
    equation.warn_unconverged_cg(
        st[half]["cg_resid"] for st in final for half, *_ in _HALVES
    )
    for st, trace in zip(final, traces):
        for half, effects_prefix, suffix in _HALVES:
            trace[f"rho_w{suffix}"] = -trace[f"rho_d{suffix}"] * trace[f"rho_o{suffix}"]
            if f"{half}_moments" in st:
                mean, sd = equation.mean_and_sd(st[f"{half}_moments"])
                trace[f"{effects_prefix}group_effect_mean"] = mean.ravel()
                trace[f"{effects_prefix}group_effect_sd"] = sd.ravel()
        trace["log_lik"] = None
        if store_log_lik:
            trace["log_lik"] = hurdle_loglik_pointwise(
                y[None, :],
                trace.pop("eta_binary").reshape(draws, -1),
                trace.pop("eta_count").reshape(draws, -1),
                trace["alpha"][:, None],
            )
    return traces
