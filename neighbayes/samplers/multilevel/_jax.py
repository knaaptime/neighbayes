"""JAX backend for the spatial multilevel Gibbs sampler.

The same sweep as :mod:`._core`, compiled: each chain runs fixed-length
``lax.scan`` chunks of sweeps (:func:`.._utils._jax_utils.run_chains_chunked`),
so no Python runs between log-density evaluations.  The linear block ``z``
uses sparsax's CHOLMOD — ``factor_solve`` (a solve and ``log|P|`` from one
factorization) inside every collapsed evaluation and ``sample_gaussian`` for
the draw — on the union pattern :class:`._core.MultilevelStructure` builds,
with ``P``'s values assembled from the same per-level polynomial terms.  The
non-centered moves solve with ``I − ρW_ℓ`` by sparsax's LU (KLU or UMFPACK,
routed by the pattern).  Slice widths adapt during warmup.

Two savings cut the factorizations per sweep (each collapsed slice evaluation
costs one):

* **The top level as a dense Schur complement.**  ``ρ_L`` and ``σ_L`` touch
  only the top block of ``P`` (``β_L, θ_L``: a few dozen rows for states).
  When that block is small, the rest of ``P`` is factored once per sweep, its
  Schur complement onto the top block formed densely, and every top-level
  evaluation becomes a small dense Cholesky; the draw of ``z`` takes the top
  block from the dense factor and the rest from the cached sparse one.
* **Cached current densities.**  Each slice starts from the density the
  previous update already computed (the ρ_0 step supplies the first), so no
  slice re-evaluates its starting point.

**Compiled once per structure.**  The sweep closes over nothing but the
model's structure — sizes, offsets, each level's process, the kind of its
log-determinant and its LU backend.  Everything that depends on the data or the
priors (``P``'s term values, ``y``, the designs, the prior scales, the ρ bounds,
each log-determinant's coefficients) reaches it as an argument.  One sweep is
kept per structure (:func:`.._utils._jax_utils.cached_sweep`), and
:func:`.._utils._jax_utils.run_chains_chunked` caches
its compiled chunk on it, so a refit — or a new dataset of the same shape, as
in a simulation study — reuses the compiled program instead of retracing.

Slice evaluations stay a hair inside each autoregressive parameter's support
(``1e-6`` of its width), because sparsax raises — it does not return ``nan``
— on a matrix that is not positive definite, and at ``ρ = ±1`` a level whose
groups have no children below can make ``P`` singular.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import sparsax
from jax.experimental import sparse as jsparse
from jax.scipy.linalg import cho_solve, solve_triangular
from sparsax import MODE_A

from ..._jax_dispatch import ensure_x64
from ..._logdet import jax_evaluator
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import cached_sweep, probe_midpoint, run_chains_chunked
from .._utils._sparsax_lu import bind_sar_solve, sar_lu, set_sparsax_lu_cache_size
from ._core import (
    PARAMETRIZATIONS,
    MultilevelGibbsPriors,
    MultilevelStructure,
    initialize,
)

_EDGE = 1e-6  # fraction of a ρ support kept clear of each end
# Largest top block handled as a dense Schur complement.  At n = 20,736 (a
# 325-group top level) the dense path cut a collapsed sweep from 18.2 to
# 16.0 ms; below 160 it is used either way.
SCHUR_MAX = 400


@dataclass(frozen=True)
class Spec:
    """The structure a compiled sweep closes over, nothing data-dependent.

    The tuples run over the levels from the units, level 0, up.
    """

    L: int
    J: tuple
    k: tuple
    off_b: tuple  # where each level's coefficients start in z
    off_t: tuple  # where each level's effects start, None for the units
    dim: int
    procs: tuple
    schur: bool
    nb0: int  # first index of the top block (β_L, θ_L) in z
    ld_kinds: tuple  # the log-determinants' kinds, None where not spatial
    lu_solves: tuple  # sparsax's LU solves (module functions), or None

    def spatial(self, ell: int) -> bool:
        return self.procs[ell] in ("lag", "error")

    def beta(self, z, ell: int):
        return z[self.off_b[ell] : self.off_b[ell] + self.k[ell]]

    def theta_slice(self, ell: int) -> slice:
        return slice(self.off_t[ell], self.off_t[ell] + self.J[ell])

    def theta(self, z, ell: int):
        return z[self.theta_slice(ell)]


def _consts_and_spec(st: MultilevelStructure, priors: MultilevelGibbsPriors):
    """Data arrays (passed to the compiled chunk) and the static structure."""
    P = st.pattern
    rows = P.indices
    cols = np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))
    up = rows <= cols

    def upper(v):
        return jnp.zeros(int(up.sum())) if v is None else jnp.asarray(v[up])

    levels, L = st.levels, st.L
    procs = [lv.process for lv in levels]
    c = {
        "Ai": jnp.asarray(rows[up], dtype=jnp.int32),
        "Aj": jnp.asarray(cols[up], dtype=jnp.int32),
        "lam": jnp.asarray(st._lam_vals[up]),
        "u": tuple(upper(v) for v in st._unit_vals),
        "v": tuple(tuple(upper(v) for v in st._vals[ell]) for ell in range(1, L + 1)),
        "q_mu": jnp.asarray(st.q_mu),
        "Cty": jnp.asarray(st.Cty),
        "y": jnp.asarray(st.y),
        "X": tuple(jnp.asarray(lv.X) for lv in levels),
        "par": tuple(jnp.asarray(lv.parent, dtype=jnp.int32) for lv in levels[:-1]),
        "W": tuple(
            jsparse.BCOO.from_scipy_sparse(lv.W.tocsr()) if lv.W is not None else None
            for lv in levels
        ),
        "Wt": tuple(
            jsparse.BCOO.from_scipy_sparse(lv.W.T.tocsr())
            if (lv.W is not None and lv.process in ("lag", "error"))
            else None
            for lv in levels
        ),
    }
    y, Wy = st.y, st.Wy
    if procs[0] in ("lag", "error"):
        c["Wy"] = jnp.asarray(Wy)
        c["yy"] = jnp.float64(y @ y)
        c["yWy"] = jnp.float64(y @ Wy)
        c["WyWy"] = jnp.float64(Wy @ Wy)
    if procs[0] in ("lag", "error"):
        W0 = levels[0].W.tocsr()
        c["Wdiag0"] = jnp.asarray(W0.diagonal())
        c["Wsq0"] = jnp.asarray(np.asarray(W0.multiply(W0).sum(axis=0)).ravel())
    if procs[0] == "lag":
        c["Ctw"] = jnp.asarray(st.Ctw)
    if procs[0] == "error":
        W0 = levels[0].W
        c["c1"] = jnp.asarray(st.C.T @ (Wy + W0.T @ y))
        c["c2"] = jnp.asarray(st.C.T @ (W0.T @ Wy))
    solves, lu = [None] * len(levels), [None] * len(levels)
    for ell in range(1, L + 1):
        if levels[ell].spatial:
            solves[ell], lu[ell] = sar_lu(levels[ell].W)
    c["lu"] = tuple(lu)
    c["prior"] = {
        "a0": jnp.float64(priors.sigma2_alpha),
        "b0": jnp.float64(priors.sigma2_beta),
        "nu": jnp.float64(priors.sigma_nu),
        "scale": jnp.float64(priors.sigma_scale),
    }
    c["lo"] = jnp.asarray([lv.rho_lower for lv in levels], dtype=jnp.float64)
    c["hi"] = jnp.asarray([lv.rho_upper for lv in levels], dtype=jnp.float64)
    c["ld"] = tuple(lv.logdet.jax_params() if lv.spatial else None for lv in levels)

    # The top block (β_L, θ_L) is z's tail.  When it is small, its rows of P
    # are handled as a dense Schur complement (see the module docstring).
    nb0 = st.off_b[L]
    db = st.dim - nb0
    schur = db <= SCHUR_MAX
    if schur:
        r_u, c_u = rows[up], cols[up]
        aa = c_u < nb0
        ab = (r_u < nb0) & (c_u >= nb0)
        bb = r_u >= nb0
        c["aa_idx"] = jnp.asarray(np.flatnonzero(aa))
        c["Ai_aa"] = jnp.asarray(r_u[aa], dtype=jnp.int32)
        c["Aj_aa"] = jnp.asarray(c_u[aa], dtype=jnp.int32)
        c["ab_idx"] = jnp.asarray(np.flatnonzero(ab))
        c["ab_r"] = jnp.asarray(r_u[ab], dtype=jnp.int32)
        c["ab_c"] = jnp.asarray(c_u[ab] - nb0, dtype=jnp.int32)
        c["bb_idx"] = jnp.asarray(np.flatnonzero(bb))
        c["bb_r"] = jnp.asarray(r_u[bb] - nb0, dtype=jnp.int32)
        c["bb_c"] = jnp.asarray(c_u[bb] - nb0, dtype=jnp.int32)
        c["Vb"] = tuple(
            jnp.zeros((db, db))
            if M is None
            else jnp.asarray(M.tocsr()[nb0:, nb0:].toarray())
            for M in st._level_terms[L]
        )
    spec = Spec(
        L=L,
        J=tuple(st.J),
        k=tuple(st.k),
        off_b=tuple(st.off_b.get(ell) for ell in range(L + 1)),
        off_t=tuple(st.off_t.get(ell) for ell in range(L + 1)),
        dim=st.dim,
        procs=tuple(procs),
        schur=schur,
        nb0=nb0,
        ld_kinds=tuple(lv.logdet.kind if lv.spatial else None for lv in levels),
        lu_solves=tuple(solves),
    )
    return c, spec


# ---------------------------------------------------------------------------
# The model's pieces.  ``c`` is :func:`_consts_and_spec`'s arrays, ``st`` a
# chain's state.
# ---------------------------------------------------------------------------


def _logdet(spec, c, ell, r):
    """``log|I − rW_ℓ|``."""
    return jax_evaluator(spec.ld_kinds[ell])(r, c["ld"][ell])


def _filter_solve(spec, c, ell, r, rhs):
    """``(I − rW_ℓ)⁻¹ rhs``."""
    return bind_sar_solve(spec.lu_solves[ell], c["lu"][ell])(r, rhs)


def _precision(spec, c, rho, sig2):
    """``P``'s values on the union pattern's upper triangle."""
    u0, u1, u2 = c["u"]
    unit = u0 + rho[0] * (u1 + rho[0] * u2) if spec.procs[0] == "error" else u0
    vals = c["lam"] + unit / sig2[0]
    for ell in range(1, spec.L + 1):
        v0, v1, v2 = c["v"][ell - 1]
        r = rho[ell]
        term = v0 + r * (v1 + r * v2) if spec.spatial(ell) else v0
        vals = vals + term / sig2[ell]
    return vals


def _linear_term(spec, c, r0, s0):
    """``q``, the linear term of ``z``'s Gaussian conditional."""
    if spec.procs[0] == "lag":
        Ct = c["Cty"] - r0 * c["Ctw"]
    elif spec.procs[0] == "error":
        Ct = c["Cty"] - r0 * c["c1"] + r0 * r0 * c["c2"]
    else:
        Ct = c["Cty"]
    return c["q_mu"] + Ct / s0


def _solve_logdet(spec, c, vals, rhs):
    """``P⁻¹`` applied to each of ``rhs``, and ``log|P|``, from one factorization."""
    return sparsax.factor_solve(
        c["Ai"], c["Aj"], vals, [(b, MODE_A) for b in rhs], want_logdet=True, n=spec.dim
    )


def _marginal(spec, c, q, rho, sig2):
    """``−½log|P| + ½qᵀP⁻¹q``: what integrating ``z`` out leaves of the density."""
    (sol,), ld = _solve_logdet(spec, c, _precision(spec, c, rho, sig2), [q])
    return -0.5 * ld + 0.5 * (q @ sol)


def _unit_resid(spec, c, z, r0):
    """The units' disturbances ``e_0``."""
    u = c["y"] - spec.theta(z, 1)[c["par"][0]]
    if spec.k[0]:
        u = u - c["X"][0] @ spec.beta(z, 0)
    if spec.procs[0] == "lag":
        return u - r0 * c["Wy"]
    if spec.procs[0] == "error":
        return u - r0 * (c["W"][0] @ u)
    return u


def _level_mean(spec, c, z, ell):
    """Level ℓ's regression and parent effects, the mean its effects are drawn about."""
    mean = jnp.zeros(spec.J[ell])
    if spec.k[ell]:
        mean = mean + c["X"][ell] @ spec.beta(z, ell)
    if ell < spec.L:
        mean = mean + spec.theta(z, ell + 1)[c["par"][ell]]
    return mean


def _level_parts(spec, c, z, ell):
    """``(p, s)`` with level ℓ's disturbances ``p + ρ_ℓ s``; ``s`` ``None`` if iid."""
    p = spec.theta(z, ell)
    if spec.k[ell]:
        p = p - c["X"][ell] @ spec.beta(z, ell)
    if ell < spec.L:
        p = p - spec.theta(z, ell + 1)[c["par"][ell]]
    if spec.procs[ell] == "lag":
        return p, -(c["W"][ell] @ spec.theta(z, ell))
    if spec.procs[ell] == "error":
        return p, -(c["W"][ell] @ p)
    return p, None


def _resid(spec, c, z, ell, rho):
    """Level ℓ's disturbances."""
    if ell == 0:
        return _unit_resid(spec, c, z, rho[0])
    p, s = _level_parts(spec, c, z, ell)
    return p if s is None else p + rho[ell] * s


# ---------------------------------------------------------------------------
# The top block (β_L, θ_L) as a dense Schur complement
# ---------------------------------------------------------------------------


def _top_term(c, r, s2):
    """The top level's own contribution to its block of ``P``."""
    V0, V1, V2 = c["Vb"]
    return (V0 + r * (V1 + r * V2)) / s2


def _top_block(spec, c, st, q):
    """Factor the rest of ``P`` once; return the pieces of the top block's marginal."""
    a, b = spec.nb0, spec.dim - spec.nb0
    vals = _precision(spec, c, st["rho"], st["sig2"])
    v_aa = vals[c["aa_idx"]]
    Pab = jnp.zeros((a, b)).at[c["ab_r"], c["ab_c"]].add(vals[c["ab_idx"]])
    qa, qb = q[:a], q[a:]
    (G, g), ld_aa = sparsax.factor_solve(
        c["Ai_aa"], c["Aj_aa"], v_aa, [(Pab, MODE_A), (qa, MODE_A)],
        want_logdet=True, n=a,
    )  # fmt: skip
    M = jnp.zeros((b, b)).at[c["bb_r"], c["bb_c"]].add(vals[c["bb_idx"]])
    Pbb = M + M.T - jnp.diag(jnp.diag(M))
    own = _top_term(c, st["rho"][spec.L], st["sig2"][spec.L])
    return {
        "S0": Pbb - own - Pab.T @ G,
        "r": qb - Pab.T @ g,
        "base": -0.5 * ld_aa + 0.5 * (qa @ g),
        "v_aa": v_aa,
        "Pab": Pab,
        "qa": qa,
    }


def _top_marginal(c, top, r, s2):
    """:func:`_marginal` at the top level's ``(ρ_L, σ_L²)``, by a dense Cholesky."""
    Lc = jnp.linalg.cholesky(top["S0"] + _top_term(c, r, s2))
    u = solve_triangular(Lc, top["r"], lower=True)
    val = top["base"] - jnp.sum(jnp.log(jnp.diag(Lc))) + 0.5 * (u @ u)
    return jnp.where(jnp.isfinite(val), val, -jnp.inf)


def _draw_z(spec, c, st, q, top, key):
    """4. ``z | everything``, the top block first when ``top`` holds its pieces."""
    rho, sig2 = st["rho"], st["sig2"]
    if top is None:
        noise = jax.random.normal(key, (spec.dim,))
        vals = _precision(spec, c, rho, sig2)
        z, _ = sparsax.sample_gaussian(c["Ai"], c["Aj"], vals, q, noise)
        return z
    k_b, k_a = jax.random.split(key)
    Lc = jnp.linalg.cholesky(top["S0"] + _top_term(c, rho[spec.L], sig2[spec.L]))
    noise = jax.random.normal(k_b, (spec.dim - spec.nb0,))
    z_b = cho_solve((Lc, True), top["r"]) + solve_triangular(Lc.T, noise, lower=False)
    z_a, _ = sparsax.sample_gaussian(
        c["Ai_aa"], c["Aj_aa"], top["v_aa"], top["qa"] - top["Pab"] @ z_b,
        jax.random.normal(k_a, (spec.nb0,)),
    )  # fmt: skip
    return jnp.concatenate([z_a, z_b])


# ---------------------------------------------------------------------------
# The steps, numbered as in :mod:`._core`.  ``keys`` is the sweep's key iterator.
# ---------------------------------------------------------------------------


def _set(st, name, ell, value):
    """``st`` with level ℓ's entry of ``name`` replaced."""
    return st | {name: st[name].at[ell].set(value)}


def _slice_rho(c, st, ell, log_density, key, tuning, width="w_rho", f0=None):
    """A slice on ``ρ_ℓ``, a hair inside its support; returns the density there too."""
    lo, hi = c["lo"][ell], c["hi"][ell]
    pad = _EDGE * (hi - lo)
    w = st[width][ell]
    r, f, left, right = jax_slice_sample_1d(
        log_density, st["rho"][ell], lo + pad, hi - pad,
        key=key, w=w, return_steps=True, log_density_x0=f0,
    )  # fmt: skip
    st = _set(st, width, ell, adapt_slice_width(w, left, right, tuning))
    return _set(st, "rho", ell, r), f


def _slice_log_sd(c, st, ell, log_density, start, key, tuning, width="w_sig", f0=None):
    """A slice on ``log σ_ℓ`` from ``start``; the caller sets ``σ_ℓ²``."""
    w = st[width][ell]
    ls, f, left, right = jax_slice_sample_1d(
        log_density, start, *_log_sd_bounds(c),
        key=key, w=w, return_steps=True, log_density_x0=f0,
    )  # fmt: skip
    return _set(st, width, ell, adapt_slice_width(w, left, right, tuning)), ls, f


def _log_sd_bounds(c):
    log_scale = jnp.log(c["prior"]["scale"])
    return log_scale - 10.0, log_scale + 5.0


def _log_t(c, v):
    """The half-*t* prior's log kernel on a sd whose square is ``v``."""
    nu, A = c["prior"]["nu"], c["prior"]["scale"]
    return -0.5 * (nu + 1.0) * jnp.log1p(v / (nu * A * A))


def _known(f, value, fallback):
    """``value`` when the slice returned a finite density ``f``, else ``fallback()``."""
    return jax.lax.cond(jnp.isfinite(f), lambda _: value, lambda _: fallback(), None)


def _unit_variance_step(spec, c, st, key):
    """1. ``σ_0² | z, ρ_0``."""
    e = _unit_resid(spec, c, st["z"], st["rho"][0])
    g = jax.random.gamma(key, c["prior"]["a0"] + 0.5 * spec.J[0])
    return _set(st, "sig2", 0, (c["prior"]["b0"] + 0.5 * (e @ e)) / g)


def _unit_lag_step(spec, c, st, key, tuning):
    """2. ``ρ_0`` of a lag with ``z`` integrated out; returns :func:`_marginal` there.

    The density is a quadratic in ``ρ_0`` plus the log-determinant, from one
    factorization.
    """
    s0 = st["sig2"][0]
    a = c["q_mu"] + c["Cty"] / s0
    b = c["Ctw"] / s0
    vals = _precision(spec, c, st["rho"], st["sig2"])
    (Pa, Pb), ld_P = _solve_logdet(spec, c, vals, [a, b])
    c0 = -0.5 * c["yy"] / s0 + 0.5 * (a @ Pa)
    c1 = c["yWy"] / s0 - (a @ Pb)
    c2 = -0.5 * c["WyWy"] / s0 + 0.5 * (b @ Pb)

    def log_density(r):
        return _logdet(spec, c, 0, r) + c0 + r * (c1 + r * c2)

    st, _ = _slice_rho(c, st, 0, log_density, key, tuning)
    r = st["rho"][0]
    quad = (a @ Pa) - 2.0 * r * (a @ Pb) + r * r * (b @ Pb)
    return st, -0.5 * ld_P + 0.5 * quad


def _unit_error_step(spec, c, st, key, tuning):
    """2. ``λ_0`` of an error process, as :func:`_unit_lag_step`: one factorization each."""
    sig2, s0 = st["sig2"], st["sig2"][0]

    def yy_filtered(lam):
        return c["yy"] - 2.0 * lam * c["yWy"] + lam * lam * c["WyWy"]

    def log_density(lam):
        q = _linear_term(spec, c, lam, s0)
        vals = _precision(spec, c, st["rho"].at[0].set(lam), sig2)
        (sol,), ld = _solve_logdet(spec, c, vals, [q])
        return (
            _logdet(spec, c, 0, lam)
            - 0.5 * ld
            - 0.5 * yy_filtered(lam) / s0
            + 0.5 * (q @ sol)
        )

    new, f = _slice_rho(c, st, 0, log_density, key, tuning)
    lam = new["rho"][0]
    q = _linear_term(spec, c, lam, s0)
    return new, _known(
        f,
        f - _logdet(spec, c, 0, lam) + 0.5 * yy_filtered(lam) / s0,
        lambda: _marginal(spec, c, q, new["rho"], sig2),
    )


def _collapsed_step(spec, c, st, ell, q, marg, keys, tuning):
    """3. ``ρ_ℓ`` and ``σ_ℓ`` with ``z`` integrated out.

    ``marg`` is :func:`_marginal` at the current state; returned updated.
    """
    if spec.spatial(ell):
        old = st

        def log_density_rho(r):
            rho = old["rho"].at[ell].set(r)
            return _logdet(spec, c, ell, r) + _marginal(spec, c, q, rho, old["sig2"])

        st, f = _slice_rho(
            c, st, ell, log_density_rho, next(keys), tuning,
            f0=_logdet(spec, c, ell, st["rho"][ell]) + marg,
        )  # fmt: skip
        rho = st["rho"]
        marg = _known(
            f,
            f - _logdet(spec, c, ell, rho[ell]),
            lambda: _marginal(spec, c, q, rho, old["sig2"]),
        )

    rho, sig2 = st["rho"], st["sig2"]

    def log_density_sd(ls):
        moved = sig2.at[ell].set(jnp.exp(2.0 * ls))
        return _collapsed_sd_prior(spec, c, ell, ls) + _marginal(spec, c, q, rho, moved)

    start = jnp.clip(0.5 * jnp.log(sig2[ell]), *_log_sd_bounds(c))
    st, ls, f = _slice_log_sd(
        c, st, ell, log_density_sd, start, next(keys), tuning,
        f0=_collapsed_sd_prior(spec, c, ell, start) + marg,
    )  # fmt: skip
    st = _set(st, "sig2", ell, jnp.exp(2.0 * ls))
    marg = _known(
        f,
        f - _collapsed_sd_prior(spec, c, ell, ls),
        lambda: _marginal(spec, c, q, rho, st["sig2"]),
    )
    return st, marg


def _collapsed_sd_prior(spec, c, ell, ls):
    """``log σ_ℓ``'s prior and the ``σ_ℓ^{−J}`` that ``P`` leaves out."""
    return -spec.J[ell] * ls + _log_t(c, jnp.exp(2.0 * ls)) + ls


def _collapsed_top_step(spec, c, st, top, keys, tuning):
    """3. ``ρ_L`` and ``σ_L`` through the dense Schur complement."""
    L = spec.L
    if spec.spatial(L):
        s2 = st["sig2"][L]
        st, _ = _slice_rho(
            c, st, L,
            lambda r: _logdet(spec, c, L, r) + _top_marginal(c, top, r, s2),
            next(keys), tuning,
        )  # fmt: skip
    r = st["rho"][L]

    def log_density_sd(ls):
        prior = _collapsed_sd_prior(spec, c, L, ls)
        return prior + _top_marginal(c, top, r, jnp.exp(2.0 * ls))

    start = jnp.clip(0.5 * jnp.log(st["sig2"][L]), *_log_sd_bounds(c))
    st, ls, _ = _slice_log_sd(c, st, L, log_density_sd, start, next(keys), tuning)
    return _set(st, "sig2", L, jnp.exp(2.0 * ls))


def _centered_step(spec, c, st, ell, keys, tuning):
    """5. ``σ_ℓ`` and ``ρ_ℓ`` given ``z``."""
    nu, A = c["prior"]["nu"], c["prior"]["scale"]
    p, s = _level_parts(spec, c, st["z"], ell)
    e = p if s is None else p + st["rho"][ell] * s
    # The half-t is a scale mixture of inverse gammas, ``aux`` the mixing scale.
    aux = (nu / st["sig2"][ell] + 1.0 / A**2) / jax.random.gamma(
        next(keys), 0.5 * (nu + 1.0)
    )
    s2 = (0.5 * (e @ e) + nu / aux) / jax.random.gamma(
        next(keys), 0.5 * (spec.J[ell] + nu)
    )
    st = _set(_set(st, "aux", ell, aux), "sig2", ell, s2)
    if s is None:
        return st
    pp, ps, ss = p @ p, p @ s, s @ s

    def log_density(r):
        return _logdet(spec, c, ell, r) - 0.5 * (pp + r * (2.0 * ps + r * ss)) / s2

    return _slice_rho(c, st, ell, log_density, next(keys), tuning)[0]


def _noncentered_step(spec, c, st, ell, keys, tuning):
    """6. ``ρ_ℓ`` and ``σ_ℓ`` given the standardized disturbances ``ε̃_ℓ``.

    The effects ``θ_ℓ = a(ρ) + σ b(ρ)`` follow; what they enter is the level
    below, ``m``, whose Gaussian log-likelihood is ``−½(‖Gθ‖² − 2hᵀθ)/σ_m²``.
    """
    m, proc = ell - 1, spec.procs[ell]
    z, rho = st["z"], st["rho"]
    par, r_m, s2 = c["par"][m], rho[m], st["sig2"][m]
    sd = jnp.sqrt(st["sig2"][ell])
    eps = _resid(spec, c, z, ell, rho) / sd
    mean = _level_mean(spec, c, z, ell)

    def G(theta):
        g = theta[par]
        return g - r_m * (c["W"][m] @ g) if spec.procs[m] == "error" else g

    def Gt(v):
        if spec.procs[m] == "error":
            v = v - r_m * (c["Wt"][m] @ v)
        return jax.ops.segment_sum(v, par, num_segments=spec.J[ell])

    h = Gt(_resid(spec, c, z, m, rho) + G(spec.theta(z, ell)))

    def solve(r, v):
        return _filter_solve(spec, c, ell, r, v)

    if spec.spatial(ell):

        def log_density_rho(r):
            if proc == "lag":
                theta = solve(r, mean + sd * eps)
            else:
                theta = mean + sd * solve(r, eps)
            g = G(theta)
            return -0.5 * ((g @ g) - 2.0 * (h @ theta)) / s2

        st, _ = _slice_rho(
            c, st, ell, log_density_rho, next(keys), tuning, width="w_nc"
        )
    r = st["rho"][ell]
    a = solve(r, mean) if proc == "lag" else mean
    b = solve(r, eps) if spec.spatial(ell) else eps
    Ga, Gb = G(a), G(b)
    P_s = (Gb @ Gb) / s2
    h_s = ((h @ b) - (Ga @ Gb)) / s2

    def log_density_sd(ls):
        v = jnp.exp(ls)
        return -0.5 * P_s * v * v + h_s * v + _log_t(c, v * v) + ls

    start = jnp.clip(jnp.log(sd), *_log_sd_bounds(c))
    st, ls, _ = _slice_log_sd(
        c, st, ell, log_density_sd, start, next(keys), tuning, width="w_snc"
    )
    sd = jnp.exp(ls)
    z = z.at[spec.theta_slice(ell)].set(a + sd * b)
    return _set(st, "sig2", ell, sd * sd) | {"z": z}


def _unit_loglik(spec, c, st):
    """The units' pointwise log-likelihood and the joint one.

    With a spatial unit level each unit is conditioned on the others
    (:func:`._core.unit_loglik_pointwise`).
    """
    r, s0 = st["rho"][0], st["sig2"][0]
    e = _unit_resid(spec, c, st["z"], r)
    own = -0.5 * e * e / s0 - 0.5 * jnp.log(2.0 * jnp.pi * s0)
    joint = jnp.sum(own)
    if spec.spatial(0):
        joint = joint + _logdet(spec, c, 0, r)
        g = (e - r * (c["Wt"][0] @ e)) / s0
        q = (1.0 - 2.0 * r * c["Wdiag0"] + r**2 * c["Wsq0"]) / s0
        own = -0.5 * jnp.log(2.0 * jnp.pi) + 0.5 * jnp.log(q) - 0.5 * g * g / q
    return own, joint


def _make_sweep(
    spec: Spec, parametrization: str, store_theta: bool, store_log_lik: bool
):
    """``sweep(state, key, tuning, consts) -> (state, trace)`` for one chain."""
    levels = range(1, spec.L + 1)

    def sweep(st, key, tuning, c):
        keys = iter(jax.random.split(key, 4 + 8 * (spec.L + 1)))
        st = _unit_variance_step(spec, c, st, next(keys))
        marg = None  # _marginal at the current state, when a step has left it
        if spec.spatial(0):
            step = _unit_lag_step if spec.procs[0] == "lag" else _unit_error_step
            st, marg = step(spec, c, st, next(keys), tuning)

        q = _linear_term(spec, c, st["rho"][0], st["sig2"][0])
        top = None
        if parametrization == "collapsed":
            for ell in levels[:-1] if spec.schur else levels:
                if marg is None:
                    marg = _marginal(spec, c, q, st["rho"], st["sig2"])
                st, marg = _collapsed_step(spec, c, st, ell, q, marg, keys, tuning)
            if spec.schur:
                top = _top_block(spec, c, st, q)
                st = _collapsed_top_step(spec, c, st, top, keys, tuning)

        st = st | {"z": _draw_z(spec, c, st, q, top, next(keys))}
        if parametrization in ("interweave", "centered"):
            for ell in levels:
                st = _centered_step(spec, c, st, ell, keys, tuning)
        if parametrization in ("interweave", "noncentered"):
            for ell in levels:
                st = _noncentered_step(spec, c, st, ell, keys, tuning)

        z = st["z"]
        trace = {
            "rho": st["rho"],
            "sigma": jnp.sqrt(st["sig2"]),
            "beta": tuple(spec.beta(z, ell) for ell in range(spec.L + 1)),
        }
        if store_theta:
            trace["theta"] = tuple(spec.theta(z, ell) for ell in levels)
        if store_log_lik:
            trace["log_lik"], trace["log_joint"] = _unit_loglik(spec, c, st)
        return st, trace

    return sweep


def run_multilevel_jax(
    st: MultilevelStructure,
    priors: MultilevelGibbsPriors,
    draws: int,
    tune: int,
    chains: int,
    seeds,
    *,
    thin: int = 1,
    parametrization: str = "collapsed",
    store_theta: bool = True,
    store_log_lik: bool = False,
    progressbar: bool = False,
    probes: dict | None = None,
) -> list[dict]:
    """Run ``chains`` chains; returns one trace dict per chain, as the NumPy runner.

    ``probes`` maps a level to the
    :class:`~neighbayes._logdet._probe_check.WarmupProbes` that sizes its
    stochastic log-determinant halfway through warmup; that level's
    ``logdet`` must be the one it starts from.
    """
    if parametrization not in PARAMETRIZATIONS:
        raise ValueError(
            f"parametrization must be one of {PARAMETRIZATIONS}, got {parametrization!r}"
        )
    ensure_x64()
    set_sparsax_lu_cache_size(max(32, 6 * chains))
    consts, spec = _consts_and_spec(st, priors)
    sweep = cached_sweep(
        ("multilevel", spec, parametrization, store_theta, store_log_lik),
        lambda: _make_sweep(spec, parametrization, store_theta, store_log_lik),
    )

    L = spec.L
    states, warm_keys, draw_keys = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        init = initialize(st, priors, rng)
        w_rho = np.array(
            [0.1 * (lv.rho_upper - lv.rho_lower) for lv in st.levels], dtype=np.float64
        )
        states.append(
            {
                "z": jnp.asarray(init.z),
                "rho": jnp.asarray(init.rho),
                "sig2": jnp.asarray(init.sig2),
                "aux": jnp.asarray(init.aux),
                "w_rho": jnp.asarray(w_rho),
                "w_nc": jnp.asarray(w_rho),
                "w_sig": jnp.full(L + 1, 0.5),
                "w_snc": jnp.full(L + 1, 0.5),
            }
        )
        k_int = int(rng.integers(0, 2**31 - 1))
        warm_keys.append(jax.random.PRNGKey(k_int))
        draw_keys.append(jax.random.fold_in(jax.random.PRNGKey(k_int), 1))

    _, traces = run_chains_chunked(
        sweep,
        states,
        warm_keys,
        draw_keys,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="multilevel",
        consts=consts,
        on_warmup_midpoint=probe_midpoint(
            [
                (
                    p,
                    lambda t, ell=ell: t["rho"][:, ell],
                    lambda c, ell=ell: c["ld"][ell],
                )
                for ell, p in probes.items()
            ]
        )
        if probes
        else None,
    )

    n_keep = draws // thin
    sl = slice(None, None, thin)
    out = []
    for ch in range(chains):
        res = {
            "rho": np.asarray(traces["rho"][ch])[sl][:n_keep],
            "sigma": np.asarray(traces["sigma"][ch])[sl][:n_keep],
        }
        for ell in range(L + 1):
            if spec.k[ell]:
                res[f"beta_{ell}"] = np.asarray(traces["beta"][ell][ch])[sl][:n_keep]
            if ell >= 1 and store_theta:
                res[f"theta_{ell}"] = np.asarray(traces["theta"][ell - 1][ch])[sl][
                    :n_keep
                ]
        if store_log_lik:
            res["log_lik"] = np.asarray(traces["log_lik"][ch])[sl][:n_keep]
            res["log_joint"] = np.asarray(traces["log_joint"][ch])[sl][:n_keep]
        out.append(res)
    return out
