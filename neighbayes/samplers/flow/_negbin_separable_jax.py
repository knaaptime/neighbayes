r"""JAX port of the exact separable NB flow sampler (:mod:`._negbin_separable`).

The same sweep — ``θ`` along the Fisher information's eigenvectors, the levels,
``(a, b)`` along their warmup covariance's with ``θ`` sheared along its
regression on them, then ``α`` — compiled into one XLA program per chunk of
sweeps, the chains run thread-per-chain through
:func:`.._utils._jax_utils.run_chains_chunked`.  Periods whose full-rank columns
coincide share one *key* and its two-sided solve, as in the Pólya–Gamma
sampler this one replaced.  The warmup schedule, the live cells and their
count are data, so fits of different lengths and masks share one compiled
program.  Each level set is drawn at once, with a fixed number of Newton
steps to each mode.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

from ..._jax_dispatch import ensure_x64
from .._utils._beta_prior import beta_prior_precision
from .._utils._jax_draws import dispersion_draw, effects_sd_draw
from .._utils._jax_slice import jax_slice_along
from .._utils._jax_utils import cached_sweep, padded_value_counts, run_chains_chunked
from .._utils._sparsax_lu import bind_sar_solve, sar_lu, set_sparsax_lu_cache_size
from ..polya_gamma._negbin import _nb_loglik_pointwise
from ._design import FlowDesignStructure
from ._equation_jax import (
    add_to_moments,
    filter_design,
    mean_and_sd,
    no_moments,
)
from ._negbin_separable import (
    _AB_MIN_DRAWS,
    _AB_REFRESH,
    _AB_START,
    _AB_WIDTH,
    _FISHER_EVERY,
    _FISHER_FIRST,
    _LEVEL_AXES,
    _LEVEL_DF,
    _LEVEL_MAX_STEP,
    _LEVEL_NEWTON,
    _THETA_WIDTH,
    FlowLevels,
    live_cells,
)


class LevelSet(NamedTuple):
    """One set of levels as the sweep sees it (:class:`._negbin_separable.FlowLevels`)."""

    kind: str
    random: bool
    flat: bool
    baseline: bool

    @property
    def axes(self):
        """The axes of ``(T, n, n)`` the set's levels are constant over."""
        return _LEVEL_AXES[self.kind]

    @property
    def ndim(self) -> int:
        return 2 if self.kind == "pair" else 1

    def spread(self, v):
        """Levels, one per member, broadcast against the stack."""
        return jnp.expand_dims(v, self.axes)


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``data``."""

    n: int
    T: int
    k: int
    cheap: tuple[int, ...]  # the rank-one columns
    full: tuple[int, ...]  # the full-rank columns
    n_keys: int
    lu_solve: Callable
    alpha_fixed: bool
    levels: tuple[LevelSet, ...]
    keep_pair_draws: bool
    store_eta: bool


def _spec_and_data(
    y,
    W_csc,
    struct: FlowDesignStructure,
    priors,
    tune,
    levels: FlowLevels,
    cell_mask=None,
    keep_pair_draws=True,
    offset=None,
    store_eta=False,
) -> tuple[Spec, dict]:
    """The sweep's static settings and the arrays it reads.

    ``levels`` and ``cell_mask`` as :class:`._negbin_separable.SeparableNegBinChain`;
    without ``keep_pair_draws`` the sweep keeps the pair levels' running
    moments in its state instead of tracing them.
    """
    n, T, k = struct.n, struct.T, struct.k
    k_e = len(struct.full_cols)
    mu0, P0, _ = beta_prior_precision(priors.beta_mu, None, priors.beta_cov, k)
    lower, upper = priors.rho_bounds
    y_np = np.asarray(y, dtype=np.float64)
    live = live_cells(y_np, T, n, levels, cell_mask)
    y_vals, y_counts = padded_value_counts(y_np[live.ravel() > 0])
    keys = sorted({tuple(int(i) for i in struct.f_idx[t]) for t in range(T)})
    lu_solve, sar = sar_lu(W_csc)
    sets = levels.sets
    data = {
        "y": jnp.asarray(y_np),
        # The offset adds to every log mean after the filter, a fixed level.
        "off": jnp.asarray(
            np.zeros(y_np.size) if offset is None else np.ravel(offset),
            dtype=jnp.float64,
        ),
        "live": jnp.asarray(live),
        "n_obs": jnp.float64(live.sum()),
        "lev_mu": jnp.asarray([st.mu for st in sets], dtype=jnp.float64),
        "lev_scale": jnp.asarray(
            [st.scale if np.isfinite(st.scale) else 1.0 for st in sets],
            dtype=jnp.float64,
        ),
        "F": jnp.asarray(np.stack(struct.F)) if k_e else jnp.zeros((0, n, n)),
        "U": jnp.asarray(struct.U),
        "V": jnp.asarray(struct.V),
        "mu0": jnp.asarray(mu0),
        "P0": jnp.asarray(P0),
        "ab_lo": jnp.float64(-np.log1p(-lower)),
        "ab_hi": jnp.float64(-np.log1p(-upper)),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "alpha_nu": jnp.float64(priors.alpha_nu),
        "y_vals": jnp.asarray(y_vals),
        "y_counts": jnp.asarray(y_counts),
        "ui": jnp.asarray(struct.u_idx, dtype=jnp.int32),  # (T, k_c)
        "vi": jnp.asarray(struct.v_idx, dtype=jnp.int32),
        "f_idx": jnp.asarray(struct.f_idx, dtype=jnp.int32),  # (T, k_e)
        "key_of_t": jnp.asarray(
            [keys.index(tuple(int(i) for i in struct.f_idx[t])) for t in range(T)],
            dtype=jnp.int32,
        ),
        "key_idx": jnp.asarray(
            np.asarray(keys, dtype=np.int32).reshape(len(keys), k_e)
        ),
        "tune": jnp.int32(tune),
        "sar": sar,
    }
    spec = Spec(
        n=n,
        T=T,
        k=k,
        cheap=tuple(int(c) for c in struct.cheap_cols),
        full=tuple(int(c) for c in struct.full_cols),
        n_keys=len(keys),
        lu_solve=lu_solve,
        alpha_fixed=getattr(priors, "alpha_fixed", None) is not None,
        levels=tuple(
            LevelSet(st.kind, st.random, st.flat, levels.baseline(i))
            for i, st in enumerate(sets)
        ),
        keep_pair_draws=bool(keep_pair_draws),
        store_eta=bool(store_eta),
    )
    return spec, data


# ---------------------------------------------------------------------------
# The filtered design.  ``d`` is :func:`_spec_and_data`'s data.
# ---------------------------------------------------------------------------


def _filtered(spec, d, a, b, stack):
    """``(L_o⁻¹ S_i L_d⁻ᵀ, L_o⁻¹U, L_d⁻¹V)`` at ``(a, b)`` for each slice of ``stack``."""
    solve = bind_sar_solve(spec.lu_solve, d["sar"])
    rho_d, rho_o = -jnp.expm1(-a), -jnp.expm1(-b)
    return filter_design(solve, rho_d, rho_o, stack, d["U"], d["V"])


def _columns(spec, d, a, b):
    """``U = A⁻¹X/m`` at ``(a, b)``, one coefficient a slice: ``(k, T, n, n)``."""
    full, A, B = _filtered(spec, d, a, b, d["F"])
    cols = jnp.zeros((spec.k, spec.T, spec.n, spec.n))
    if spec.cheap:
        cheap = jnp.einsum("otj,dtj->jtod", A[:, d["ui"]], B[:, d["vi"]])
        cols = cols.at[np.array(spec.cheap)].set(cheap)
    if spec.full:
        by_column = full[d["f_idx"]].transpose(1, 0, 2, 3)
        cols = cols.at[np.array(spec.full)].set(by_column)
    return cols * jnp.exp(-(a + b))


def _filtered_mean(spec, d, a, b, theta):
    """``A⁻¹Xθ/m`` at ``(a, b)``, ``(T, n, n)``: one two-sided solve per key."""
    rows = jnp.repeat(jnp.arange(spec.n_keys), len(spec.full))
    C = (
        jnp.zeros((spec.n_keys, d["F"].shape[0]))
        .at[rows, d["key_idx"].ravel()]
        .add(jnp.tile(theta[np.array(spec.full, int)], spec.n_keys))
    )
    full, A, B = _filtered(spec, d, a, b, jnp.tensordot(C, d["F"], axes=1))

    def period(t):
        e = full[d["key_of_t"][t]]
        if spec.cheap:
            coef = theta[np.array(spec.cheap)]
            e = e + (A[:, d["ui"][t]] * coef) @ B[:, d["vi"][t]].T
        return e

    return jax.lax.map(period, np.arange(spec.T)) * jnp.exp(-(a + b))


# ---------------------------------------------------------------------------
# Densities
# ---------------------------------------------------------------------------


def _nb_loglik(d, eta, alpha):
    """The live cells' NB2 log-likelihood, up to terms in ``alpha`` alone."""
    y = d["y"]
    return jnp.sum(
        d["live"].ravel() * (y * eta - (y + alpha) * jnp.logaddexp(eta, jnp.log(alpha)))
    )


def _theta_log_prior(d, theta, s):
    """The prior of ``β = θ e^{-s}``, ``s = a + b``, as a function of ``θ``."""
    dev = theta * jnp.exp(-s) - d["mu0"]
    return -0.5 * dev @ d["P0"] @ dev


# ---------------------------------------------------------------------------
# The levels: origin, destination, pair and period sets added after the filter
# ---------------------------------------------------------------------------


def _level_sum(spec, lev):
    """Every set's levels on the stack, ``(T, n, n)``."""
    out = jnp.zeros((spec.T, spec.n, spec.n))
    for group, v in zip(spec.levels, lev, strict=True):
        out = out + group.spread(v)
    return out


def _level_parts(spec, d, stack):
    """The parts of ``stack`` each set absorbs (see :mod:`._negbin_separable`)."""
    M = d["live"]
    parts, rest = [], stack
    for group in spec.levels:
        live = jnp.maximum(jnp.sum(M, axis=group.axes), 1.0)
        part = jnp.sum(rest * M, axis=group.axes) / live
        parts.append(part)
        rest = rest - group.spread(part)
    for i, group in enumerate(spec.levels):
        if group.baseline:
            # The first member is held at the prior mean; the first set takes
            # up what it would have absorbed.
            lead = parts[i].shape[: parts[i].ndim - group.ndim]
            c = parts[i].reshape(lead + (-1,))[..., 0]
            first = spec.levels[0].ndim
            parts[i] = parts[i] - jnp.expand_dims(c, tuple(range(-group.ndim, 0)))
            parts[0] = parts[0] + jnp.expand_dims(c, tuple(range(-first, 0)))
    return parts


def _level_precisions(spec, d, tau):
    """Each set's prior precision, 0 for a flat one."""
    return [
        1.0 / tau[i] ** 2
        if group.random
        else (0.0 if group.flat else 1.0 / d["lev_scale"][i] ** 2)
        for i, group in enumerate(spec.levels)
    ]


def _level_log_prior(spec, d, lev, tau):
    out = 0.0
    for i, prec in enumerate(_level_precisions(spec, d, tau)):
        if not spec.levels[i].flat:
            out = out - 0.5 * prec * jnp.sum((lev[i] - d["lev_mu"][i]) ** 2)
    return out


def _level_draw(spec, d, group, base, alpha, current, mu, prec, key):
    """Every level of a set at once, by independence MH from a *t* at each mode.

    ``base`` is ``η`` without the set (see :func:`._negbin_separable._level_draw`).
    """
    M, Y = d["live"], d["y"].reshape(spec.T, spec.n, spec.n)
    ax, la = group.axes, jnp.log(alpha)
    yM, aM = Y * M, (Y + alpha) * M
    sy = yM.sum(axis=ax)
    live = M.sum(axis=ax) > 0

    def logp(v):
        e = base + group.spread(v)
        ll = (yM * e - aM * jnp.logaddexp(e, la)).sum(axis=ax)
        return ll - 0.5 * prec * (v - mu) ** 2

    def success(x):
        return jax.nn.sigmoid(base + group.spread(x) - la)

    def newton(_, x):
        p = success(x)
        grad = sy - (aM * p).sum(axis=ax) - prec * (x - mu)
        hess = (aM * p * (1.0 - p)).sum(axis=ax) + prec
        step = jnp.clip(
            grad / jnp.where(live, hess, 1.0), -_LEVEL_MAX_STEP, _LEVEL_MAX_STEP
        )
        return x + jnp.where(live, step, 0.0)

    lse = logsumexp(jnp.where(M > 0, base, -jnp.inf), axis=ax)
    start = jnp.where(live, jnp.log(sy + 0.5) - jnp.where(live, lse, 0.0), mu)
    mode = jax.lax.fori_loop(0, _LEVEL_NEWTON, newton, start)
    p = success(mode)
    info = (aM * p * (1.0 - p)).sum(axis=ax) + prec
    sd = 1.0 / jnp.sqrt(jnp.where(live, info, 1.0))

    def logq(v):
        z = (v - mode) / sd
        return -0.5 * (_LEVEL_DF + 1.0) * jnp.log1p(z * z / _LEVEL_DF)

    k_t, k_u = jax.random.split(key)
    prop = mode + sd * jax.random.t(k_t, _LEVEL_DF, mode.shape)
    ratio = logp(prop) - logp(current) + logq(current) - logq(prop)
    accept = live & (jnp.log(jax.random.uniform(k_u, mode.shape)) < ratio)
    return jnp.where(accept, prop, current)


# ---------------------------------------------------------------------------
# The steps, numbered as in :mod:`._negbin_separable`.  Each takes the chain's state
# ``st`` and ``eta``, the stacked log means, and returns both.
# ---------------------------------------------------------------------------


def _theta_step(spec, d, st, k_slice, k_order, tuning):
    """1. ``θ | a, b, α`` along the Fisher information's eigenvectors.

    The levels follow the parts of the moved column they absorb.
    """
    a, b, alpha, tau, lev, it = (st[v] for v in ("a", "b", "alpha", "tau", "lev", "it"))
    k, s = spec.k, a + b
    cols = _columns(spec, d, a, b)
    eta = jnp.tensordot(st["theta"], cols, axes=1) + _level_sum(spec, lev)
    eta = eta.ravel() + d["off"]
    parts = _level_parts(spec, d, cols)
    for group, part in zip(spec.levels, parts, strict=True):
        cols = cols - group.spread(part)
    cols = cols.reshape(k, -1)
    parts = [part.reshape(k, -1) for part in parts]

    def fisher(_):
        w = alpha * jax.nn.sigmoid(eta - jnp.log(alpha)) * d["live"].ravel()
        H = (cols * w) @ cols.T + d["P0"] * jnp.exp(-2.0 * s)
        for part, prec in zip(parts, _level_precisions(spec, d, tau), strict=True):
            H = H + prec * (part @ part.T)
        lam, vectors = jnp.linalg.eigh(H)
        return vectors, 2.0 / jnp.sqrt(jnp.maximum(lam, 1e-12))

    refresh = tuning & ((it < _FISHER_FIRST) | (it % _FISHER_EVERY == 0))
    dirs, widths = jax.lax.cond(
        refresh, fisher, lambda _: (st["th_dirs"], st["th_w"]), None
    )
    moved_cols = dirs.T @ cols
    moved_levels = [-(dirs.T @ part) for part in parts]
    order = jax.random.permutation(k_order, k)

    def log_density(theta, eta, lev):
        return (
            _nb_loglik(d, eta, alpha)
            + _theta_log_prior(d, theta, s)
            + _level_log_prior(spec, d, lev, tau)
        )

    def along(i, carry):
        theta, eta, f, lev = carry
        j = order[i]
        v, dv = dirs[:, j], moved_cols[j]
        dlev = [D[j].reshape(x.shape) for D, x in zip(moved_levels, lev, strict=True)]

        def at(t):
            new = tuple(x + t * dx for x, dx in zip(lev, dlev, strict=True))
            return theta + t * v, eta + t * dv, new

        t, f, _, _ = jax_slice_along(
            lambda t, c: (log_density(*at(t)), None, c),
            f,
            None,
            None,
            widths[j],
            jax.random.fold_in(k_slice, i),
        )
        theta, eta, lev = at(t)
        return theta, eta, f, lev

    f = log_density(st["theta"], eta, lev)
    theta, eta, _, lev = jax.lax.fori_loop(
        0, k, along, (st["theta"], eta, f, tuple(lev))
    )
    st = st | {"theta": theta, "lev": lev, "th_dirs": dirs, "th_w": widths}
    return st, eta


def _levels_step(spec, d, st, eta, key):
    """The levels, the shifts between random sets, and the random sets' sds."""
    sets, alpha, mu = spec.levels, st["alpha"], d["lev_mu"]
    lev, tau = list(st["lev"]), list(st["tau"])
    precs = _level_precisions(spec, d, tau)
    m = len(sets)
    keys = jax.random.split(key, 3 * m + 1)
    E = eta.reshape(spec.T, spec.n, spec.n)
    for i, group in enumerate(sets):
        base = E - group.spread(lev[i])
        new = _level_draw(spec, d, group, base, alpha, lev[i], mu[i], precs[i], keys[i])
        if group.baseline:
            new = new.reshape(-1).at[0].set(mu[i]).reshape(new.shape)
        lev[i] = new
        E = base + group.spread(new)
    for i in range(m - 1):
        if not (sets[i].random and sets[i + 1].random):
            continue
        # c in (l_i + c, l_j − c), η unchanged: a Gaussian conditional.
        pi, pj = precs[i], precs[i + 1]
        prec = lev[i].size * pi + lev[i + 1].size * pj
        mean = (
            pi * jnp.sum(mu[i] - lev[i]) + pj * jnp.sum(lev[i + 1] - mu[i + 1])
        ) / prec
        c = mean + jax.random.normal(keys[m + i]) / jnp.sqrt(prec)
        lev[i], lev[i + 1] = lev[i] + c, lev[i + 1] - c
    for i, group in enumerate(sets):
        if group.random:
            ss = jnp.sum((lev[i] - mu[i]) ** 2)
            tau[i] = effects_sd_draw(
                tau[i], ss, lev[i].size, d["lev_scale"][i], keys[2 * m + i]
            )
    return st | {"lev": tuple(lev), "tau": tuple(tau)}, E.ravel()


def _ab_step(spec, d, st, eta, k_slice, k_order):
    """2. ``(a, b)`` with ``θ`` sheared along its regression on them.

    The Jacobian is ``e^{-(k+1)(a+b)}``; each level's total is held.
    """
    alpha, tau, lev = st["alpha"], st["tau"], st["lev"]
    dirs, widths, shear = st["ab_dirs"], st["ab_w"], st["ab_shear"]
    k1 = spec.k + 1.0
    here = jnp.concatenate([jnp.stack([st["a"], st["b"]]), st["theta"]])
    F = (eta - d["off"]).reshape(spec.T, spec.n, spec.n) - _level_sum(spec, lev)
    hold = [v + part for v, part in zip(lev, _level_parts(spec, d, F), strict=True)]

    def log_density(z, eta, lev):
        s = z[0] + z[1]
        val = _nb_loglik(d, eta, alpha) + _theta_log_prior(d, z[2:], s) - k1 * s
        return val + _level_log_prior(spec, d, lev, tau)

    def evaluate(z, carry):
        inside = jnp.all((z[:2] > d["ab_lo"]) & (z[:2] < d["ab_hi"]))
        z = jnp.where(inside, z, here)
        F = _filtered_mean(spec, d, z[0], z[1], z[2:])
        lev = tuple(
            h - part for h, part in zip(hold, _level_parts(spec, d, F), strict=True)
        )
        eta = (F + _level_sum(spec, lev)).ravel() + d["off"]
        val = log_density(z, eta, lev)
        ok = inside & jnp.isfinite(val)
        return jnp.where(ok, val, -jnp.inf), (eta, lev), carry

    order = jax.random.permutation(k_order, 2)

    def along(i, carry):
        z, f, aux = carry
        v = dirs[:, order[i]]
        v = jnp.concatenate([v, shear @ v])
        t, f, aux, _ = jax_slice_along(
            lambda t, c: evaluate(z + t * v, c),
            f,
            aux,
            None,
            widths[order[i]],
            jax.random.fold_in(k_slice, i),
        )
        return z + t * v, f, aux

    start = (here, log_density(here, eta, lev), (eta, tuple(lev)))
    z, _, (eta, lev) = jax.lax.fori_loop(0, 2, along, start)
    return st | {"a": z[0], "b": z[1], "theta": z[2:], "lev": lev}, eta


def _adapt_ab(d, st, tuning):
    """Warmup: the ``(a, b, θ)`` covariance (Welford) and step 2's directions from it."""
    it, tune = st["it"], d["tune"]
    z = jnp.concatenate([jnp.stack([st["a"], st["b"]]), st["theta"]])
    accumulate = tuning & (it >= _AB_START * tune // 5)
    count, mean, M2 = st["w_cnt"], st["w_mean"], st["w_M2"]
    count = count + accumulate.astype(jnp.int32)
    delta = z - mean
    mean = jnp.where(accumulate, mean + delta / jnp.maximum(count, 1), mean)
    M2 = jnp.where(accumulate, M2 + jnp.outer(delta, z - mean), M2)
    due = jnp.zeros((), bool)
    for q in _AB_REFRESH:
        due = due | (it == q * tune // 5)

    def directions(_):
        C = M2 / (count - 1)
        C_ab = C[:2, :2] + 1e-10 * jnp.eye(2)
        lam, vectors = jnp.linalg.eigh(C_ab)
        shear = jnp.linalg.solve(C_ab, C[:2, 2:]).T
        return vectors, 2.0 * jnp.sqrt(jnp.maximum(lam, 1e-12)), shear

    dirs, widths, shear = jax.lax.cond(
        accumulate & due & (count > _AB_MIN_DRAWS),
        directions,
        lambda _: (st["ab_dirs"], st["ab_w"], st["ab_shear"]),
        None,
    )
    return st | {
        "w_cnt": count,
        "w_mean": mean,
        "w_M2": M2,
        "ab_dirs": dirs,
        "ab_w": widths,
        "ab_shear": shear,
    }


def _alpha_step(spec, d, st, eta, key):
    """3. ``α | η``, over the live cells."""
    if spec.alpha_fixed:
        return st
    y, live, n_obs = d["y"], d["live"].ravel(), d["n_obs"]
    y_dot_eta, mu = (live * y) @ eta, jnp.exp(eta)

    def loglik(log_a):
        a = jnp.exp(log_a)
        log_mu_a = jnp.log(mu + a)
        return (
            d["y_counts"] @ gammaln(d["y_vals"] + a)
            - n_obs * gammaln(a)
            + y_dot_eta
            - (live * y) @ log_mu_a
            - a * (live @ log_mu_a)
            + n_obs * a * log_a
        )

    alpha = dispersion_draw(loglik, st["alpha"], d["alpha_sigma"], d["alpha_nu"], key)
    return st | {"alpha": alpha}


def _draws(spec, d, st):
    """The kept draws; ``{kind}_effect`` is NaN for the units with no live cell."""
    a, b = st["a"], st["b"]
    draws = {
        "rho_d": -jnp.expm1(-a),
        "rho_o": -jnp.expm1(-b),
        "beta": st["theta"] * jnp.exp(-(a + b)),
        "alpha": st["alpha"],
    }
    for group, v, tau in zip(spec.levels, st["lev"], st["tau"], strict=True):
        if spec.keep_pair_draws or group.kind != "pair":
            live = d["live"].sum(axis=group.axes) > 0
            draws[f"{group.kind}_effect"] = jnp.where(live, v, jnp.nan)
        if group.random:
            draws[f"{group.kind}_effect_sd"] = tau
    return draws


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, data) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        k_th, k_thp, k_ab, k_abp, k_al, k_lev = jax.random.split(key, 6)
        st, eta = _theta_step(spec, d, st, k_th, k_thp, tuning)
        if spec.levels:
            st, eta = _levels_step(spec, d, st, eta, k_lev)
        st, eta = _ab_step(spec, d, st, eta, k_ab, k_abp)
        st = _adapt_ab(d, st, tuning)
        st = _alpha_step(spec, d, st, eta, k_al)
        st = st | {"it": st["it"] + 1}
        if not spec.keep_pair_draws:
            for group, v in zip(spec.levels, st["lev"], strict=True):
                if group.kind == "pair":
                    moments = add_to_moments(st["moments"], v, tuning)
                    st = st | {"moments": moments}
        draws = _draws(spec, d, st)
        if spec.store_eta:
            draws["eta"] = eta
        return st, draws

    return sweep


def start_state(spec: Spec, start: dict, levels: FlowLevels):
    """A chain's starting state from ``start`` (:func:`._negbin_separable.jittered_start`)."""
    n, T, k = spec.n, spec.T, spec.k
    shapes = {"origin": (n,), "destination": (n,), "pair": (n, n), "period": (T,)}
    a, b = -np.log1p(-float(start["rho_d"])), -np.log1p(-float(start["rho_o"]))
    st = {
        "theta": jnp.asarray(start["beta"] * np.exp(a + b)),
        "a": jnp.float64(a),
        "b": jnp.float64(b),
        "alpha": jnp.float64(start["alpha"]),
        "it": jnp.int32(0),
        "th_dirs": jnp.eye(k),
        "th_w": jnp.full(k, _THETA_WIDTH),
        "ab_dirs": jnp.eye(2),
        "ab_w": jnp.full(2, _AB_WIDTH),
        "ab_shear": jnp.zeros((k, 2)),
        "w_cnt": jnp.int32(0),
        "w_mean": jnp.zeros(k + 2),
        "w_M2": jnp.zeros((k + 2, k + 2)),
        "lev": tuple(jnp.full(shapes[g.kind], g.mu) for g in levels.sets),
        "tau": tuple(jnp.float64(g.scale if g.random else 1.0) for g in levels.sets),
    }
    if not spec.keep_pair_draws and "pair" in (g.kind for g in levels.sets):
        st["moments"] = no_moments(n)
    return st


def run_chains_jax_negbin_separable(
    y,
    struct: FlowDesignStructure,
    W_csc,
    priors,
    starts,
    seeds,
    draws,
    tune,
    *,
    levels: FlowLevels | None = None,
    cell_mask=None,
    offset=None,
    keep_pair_draws=True,
    store_log_lik=False,
    progressbar=False,
):
    """The chains of :class:`._negbin_separable.SeparableNegBinChain`, run on JAX.

    ``starts`` and ``seeds`` have one entry per chain.  Returns one dict per chain
    with the keys of :meth:`._negbin_separable.SeparableNegBinChain.draw`; without
    ``keep_pair_draws`` the pair levels' is ``pair_effect_moments``, their mean
    and sd stacked.
    """
    ensure_x64()
    set_sparsax_lu_cache_size(max(32, 8 * len(seeds)))
    levels = FlowLevels(()) if levels is None else levels
    spec, data = _spec_and_data(
        y, W_csc, struct, priors, tune, levels, cell_mask, keep_pair_draws, offset,
        store_log_lik,
    )  # fmt: skip
    final, traces = run_chains_chunked(
        cached_sweep(("negbin_flow_separable", spec), lambda: _make_sweep(spec)),
        [start_state(spec, start, levels) for start in starts],
        seeds,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="negbin_flow_separable",
        consts=data,
    )
    y = np.asarray(y, dtype=np.float64)
    live = np.asarray(data["live"])
    for st, trace in zip(final, traces, strict=True):
        trace["rho_w"] = -trace["rho_d"] * trace["rho_o"]
        if store_log_lik:
            eta = np.clip(trace.pop("eta"), -30.0, 30.0)
            ll = _nb_loglik_pointwise(y, eta, trace["alpha"][:, None])
            trace["log_lik"] = np.where(live.ravel() > 0, ll, 0.0)
        if "moments" in st:
            seen = live.sum(axis=0) > 0
            moments = np.stack(mean_and_sd(st["moments"]))
            trace["pair_effect_moments"] = np.where(seen, moments, np.nan)
    return traces
