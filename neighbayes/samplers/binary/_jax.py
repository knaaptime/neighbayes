r"""JAX backend of the SAR and SEM logit and probit sampler (:mod:`._core`).

The same exact sweep, with the latent utilities updated by color rather than
one at a time.  Utilities ``i`` and ``j`` interact only through
:math:`Q_{ij} = [A^\top P A]_{ij}`, which is zero unless some row of
:math:`A = I - \rho W` touches both, so a coloring of the pattern of
:math:`(I + |W|)^\top (I + |W|)` splits them into classes that are
conditionally independent: a class is drawn at once, exactly, from

.. math::
    y^*_i \mid \cdot \sim N\!\left(y^*_i - g_i / Q_{ii},\; 1 / Q_{ii}\right)
    \text{ on the side of } 0 \text{ that } y_i \text{ fixes},
    \qquad g = A^\top P \varepsilon,

and the classes are swept in turn.  A class reads :math:`\varepsilon` on its
members' columns of :math:`A` only and its draws move it there only, so a
sweep is one pass over the nonzeros of :math:`A` whatever the number of
colors.  The logit's Kolmogorov scales come from
:func:`augax.ks_sample`, on the device.  A zero-inflated count's zero (``sign``
0, ``mixed``) has its side of zero drawn first, the positive side weighted by
``exp(logq)``, as in :func:`._core._orthant_sweep`.
"""

from __future__ import annotations

from dataclasses import dataclass

import augax
import jax
import jax.numpy as jnp
import numba
import numpy as np
import scipy.sparse as sp
import sparsax
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.special import log_ndtr, ndtr, ndtri

from ..._jax_dispatch import ensure_x64
from ..._logdet import jax_evaluator
from .._utils._beta_prior import priors_precision
from .._utils._jax_draws import effects_sd_draw
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import cached_sweep, probe_midpoint, run_chains_chunked
from .._utils._slice import start_inside
from ..negbin._core import filter_columns


@numba.njit(cache=True)
def _greedy_color(indptr, indices, n):
    """Greedy coloring of a symmetric CSR pattern, highest degree first."""
    degree = indptr[1:] - indptr[:-1]
    order = np.argsort(-degree)
    color = -np.ones(n, dtype=np.int64)
    used = np.zeros(n + 1, dtype=np.int64) - 1
    for v in order:
        for p in range(indptr[v], indptr[v + 1]):
            c = color[indices[p]]
            if c >= 0:
                used[c] = v
        c = 0
        while used[c] == v:
            c += 1
        color[v] = c
    return color


def color_classes(W) -> np.ndarray:
    """Color of each utility: classes are conditionally independent given the rest."""
    W = sp.csr_matrix(W)
    n = W.shape[0]
    B = (sp.identity(n, format="csr") + (W != 0).astype(np.float64)).astype(bool)
    C = (B.T @ B).tocsr()
    C.setdiag(False)
    C.eliminate_zeros()
    return _greedy_color(C.indptr.astype(np.int64), C.indices.astype(np.int64), n)


def class_table(color):
    """The members of each color class, padded with the out-of-range index ``n``."""
    n = color.size
    sizes = np.bincount(color)
    order = np.argsort(color, kind="stable")
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    pos = np.arange(n) - np.repeat(start, sizes)
    table = np.full((sizes.size, int(sizes.max())), n, np.int32)
    table[color[order], pos] = order
    return table


def column_table(W):
    """Column ``i`` of ``A``'s pattern as row ``i`` of padded tables.

    Returns ``(rows, ones, w)`` of shape ``(n, m)``, ``m`` the largest column
    count; padding has ``rows = 0`` and zero values, so it contributes a
    constant to every conditional and nothing to an update.
    """
    indptr, rows, ones, wvals = filter_columns(W)
    n = W.shape[0]
    counts = np.diff(indptr)
    col = np.repeat(np.arange(n), counts)
    pos = np.arange(rows.size) - np.repeat(indptr[:-1], counts)
    shape = (n, int(counts.max()))
    R = np.zeros(shape, np.int32)
    O, V = np.zeros(shape), np.zeros(shape)
    R[col, pos], O[col, pos], V[col, pos] = rows, ones, wvals
    return R, O, V


def _joint_effect_arrays(W, sem=False):
    """The units' weights and the effects' precision pattern, for a joint draw of them.

    On the upper triangle of the pattern of ``I + W + W' + W'W`` (sparsax's COO)
    ``B'B``, ``B = I - lam W``, has the values ``vI - lam vS1 + lam^2 vS2``, with
    ``S1 = W + W'`` and ``S2 = W'W``; ``r1`` and ``r2`` are their row sums, which
    carry the prior mean.  The SEM's filter also weights ``B'B`` by unit, which
    takes ``W`` and ``W'`` on the pattern and each product ``W_ki W_kj``
    (``pw``, of unit ``pk``, at entry ``pe``).
    """
    Wg = sp.csr_matrix(W, dtype=np.float64)
    Wg.sort_indices()
    G = Wg.shape[0]
    eye = sp.identity(G, format="csr")
    S1 = (Wg + Wg.T).tocsr()
    S2 = (Wg.T @ Wg).tocsr()
    pattern = (eye + abs(S1) + abs(S2)).tocsc()
    pattern.sort_indices()
    rows = pattern.indices
    cols = np.repeat(np.arange(G), np.diff(pattern.indptr))
    up = rows <= cols
    r, c = rows[up], cols[up]

    def on_pattern(M):
        return jnp.asarray(np.asarray(M.tocsr()[r, c]).ravel())

    coo = Wg.tocoo()
    out = {
        "g_rows": jnp.asarray(coo.row, dtype=jnp.int32),
        "g_cols": jnp.asarray(coo.col, dtype=jnp.int32),
        "g_vals": jnp.asarray(coo.data, dtype=jnp.float64),
        "g_Ai": jnp.asarray(r, dtype=jnp.int32),
        "g_Aj": jnp.asarray(c, dtype=jnp.int32),
        "g_vI": on_pattern(eye),
        "g_vS1": on_pattern(S1),
        "g_vS2": on_pattern(S2),
        "g_r1": jnp.asarray(np.asarray(S1.sum(axis=1)).ravel()),
        "g_r2": jnp.asarray(np.asarray(S2.sum(axis=1)).ravel()),
    }
    if sem:
        # Every pair of nonzeros in a row of W, i <= j.
        counts = np.diff(Wg.indptr)
        reps = np.repeat(counts, counts)
        left = np.repeat(np.arange(Wg.nnz), reps)
        unit = np.repeat(np.arange(G), counts)[left]
        within = np.arange(left.size) - np.repeat(np.cumsum(reps) - reps, reps)
        right = Wg.indptr[unit] + within
        keep = Wg.indices[left] <= Wg.indices[right]
        left, right, unit = left[keep], right[keep], unit[keep]
        at = np.searchsorted(
            c.astype(np.int64) * G + r,
            Wg.indices[right].astype(np.int64) * G + Wg.indices[left],
        )
        out |= {
            "g_vW": on_pattern(Wg),
            "g_vWt": on_pattern(Wg.T),
            "g_pe": jnp.asarray(at, dtype=jnp.int32),
            "g_pk": jnp.asarray(unit, dtype=jnp.int32),
            "g_pw": jnp.asarray(Wg.data[left] * Wg.data[right]),
        }
    return out


def joint_effects_draw(d, lam_c, s2, mu, dpd, pe, key, par=None):
    """``c | e``, jointly, from its sparse precision ``F'(D'PD)F + B'B / s2``.

    ``B = I - lam_c W`` is the effects' own filter, and ``F`` the model's as it
    meets them: ``I`` in the SAR (``par`` None), ``I - par W`` in the SEM.
    ``dpd`` and ``pe`` are ``D'P1`` and ``D'Pe``, the precisions and the
    precision-weighted disturbances summed by unit; ``d`` holds
    :func:`_joint_effect_arrays`.  One factorization per draw
    (:func:`sparsax.sample_gaussian`), as
    :meth:`._core.BinaryChain._draw_effects_jointly` draws it by CHOLMOD.
    """
    Ax = (d["g_vI"] - lam_c * d["g_vS1"] + lam_c * lam_c * d["g_vS2"]) / s2
    i, j = d["g_Ai"], d["g_Aj"]
    Ax = Ax + d["g_vI"] * dpd[i]
    if par is not None:
        cross = dpd[i] * d["g_vW"] + dpd[j] * d["g_vWt"]
        square = jnp.zeros(i.size).at[d["g_pe"]].add(d["g_pw"] * dpd[d["g_pk"]])
        Ax = Ax - par * cross + par * par * square
        Wt_pe = jnp.zeros(pe.size).at[d["g_cols"]].add(d["g_vals"] * pe[d["g_rows"]])
        pe = pe - par * Wt_pe
    rhs = pe + mu * (1.0 - lam_c * d["g_r1"] + lam_c * lam_c * d["g_r2"]) / s2
    c, _ = sparsax.sample_gaussian(i, j, Ax, rhs, jax.random.normal(key, pe.shape))
    return c


def _data_arrays(
    y,
    X,
    W,
    priors,
    ld_params,
    sign=None,
    unit_effects=None,
    level_shift=0.0,
    W_sem=None,
):
    """The read-only arrays every chain's sweep takes (``consts``).

    ``sign`` is each utility's side of zero, that of ``y`` by default;
    ``unit_effects`` adds random unit effects, the SEM's with one period's
    weights, ``W_sem``; ``level_shift`` as :class:`._core.BinaryChain`.
    """
    W = sp.csr_matrix(W)
    coo = W.tocoo()
    k = X.shape[1]
    b0, B0inv, _ = priors_precision(priors, k)
    if sign is None:
        sign = np.where(np.asarray(y) > 0, 1.0, -1.0)
    R, O, V = column_table(W)
    fx = unit_effects
    effects = (
        {
            "group": jnp.asarray(fx.group, dtype=jnp.int32),
            "c_mu": jnp.float64(fx.mu),
            "c_scale": jnp.float64(fx.sd_scale),
        }
        if fx is not None
        else {}
    )
    if fx is not None and (fx.spatial or W_sem is not None):
        sem = W_sem is not None
        effects.update(_joint_effect_arrays(W_sem if sem else fx.W, sem))
    if fx is not None and fx.spatial:
        effects.update(
            lam_lo=jnp.float64(fx.lam_lower), lam_hi=jnp.float64(fx.lam_upper)
        )
    return {
        **effects,
        "sign": jnp.asarray(sign, dtype=jnp.float64),
        "X": jnp.asarray(X, dtype=jnp.float64),
        "WX": jnp.asarray(W @ X, dtype=jnp.float64),
        "rows": jnp.asarray(coo.row, dtype=jnp.int32),
        "cols": jnp.asarray(coo.col, dtype=jnp.int32),
        "vals": jnp.asarray(coo.data, dtype=jnp.float64),
        "colrows": jnp.asarray(R),
        "colones": jnp.asarray(O),
        "colw": jnp.asarray(V),
        "classes": jnp.asarray(class_table(color_classes(W))),
        "b0": jnp.asarray(b0),
        "B0inv": jnp.asarray(B0inv),
        "B0inv_b0": jnp.asarray(B0inv @ b0),
        "lo": jnp.float64(priors.rho_lower),
        "hi": jnp.float64(priors.rho_upper),
        "logdet": ld_params,
        "level_shift": jnp.float64(level_shift),
        # The scale move's draw is a gamma when the prior means are zero.
        "scale_gamma": jnp.asarray(
            not np.any(b0) and (fx is None or float(fx.mu) == 0.0)
        ),
    }


#: Above this standardized bound ``Phi(-a)`` nears underflow, and the draw falls
#: back on rejection.
_TN_INVERT_MAX = 30.0


def _tn_invert(a, u):
    """``z ~ N(0, 1) | z > a`` by inversion of the uniform ``u``.

    Exact to rounding: the tail ``Phi(-a)`` is computed directly, never as
    ``1 - Phi(a)``, so the inversion keeps its precision for large ``a``.
    """
    tail = ndtr(-a)
    return jnp.where(a > 0, -ndtri(u * tail), ndtri(ndtr(a) + u * tail))


def _tn_beyond(key, a, active):
    """``z ~ N(0, 1) | z > a`` where ``active``, by exact rejection (Robert 1995)."""
    naive = a < 0.45
    alpha = 0.5 * (a + jnp.sqrt(a * a + 4.0))

    def cond(st):
        return jnp.any(~st[2])

    def body(st):
        key, z, done = st
        key, k1, k2, k3 = jax.random.split(key, 4)
        zn = jax.random.normal(k1, a.shape)
        ze = a + jax.random.exponential(k2, a.shape) / alpha
        u = jax.random.uniform(k3, a.shape)
        prop = jnp.where(naive, zn, ze)
        ok = jnp.where(naive, zn > a, u <= jnp.exp(-0.5 * (ze - alpha) ** 2))
        z = jnp.where(ok & ~done, prop, z)
        return key, z, done | ok

    _, z, _ = jax.lax.while_loop(cond, body, (key, jnp.zeros_like(a), ~active))
    return z


def _tn_standard(a, u, key, active):
    """``z ~ N(0, 1) | z > a`` where ``active``: inversion of ``u``, rejection far out.

    Above :data:`_TN_INVERT_MAX` the draw falls back on :func:`_tn_beyond`,
    with ``key``; inactive entries are zero.
    """
    far = active & (a > _TN_INVERT_MAX)
    z = jnp.where(far, 0.0, _tn_invert(jnp.minimum(a, _TN_INVERT_MAX), u))
    return jax.lax.cond(
        jnp.any(far),
        lambda zz: jnp.where(far, _tn_beyond(key, a, far), zz),
        lambda zz: zz,
        z,
    )


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``consts``.

    ``n`` counts utilities, every period's, and ``T`` the periods sharing one
    log-determinant of kind ``logdet_kind``.  ``mixed`` draws the unknown sides
    (``sign`` 0) too: it reads ``logq`` from the consts and keeps each
    utility's probability of the negative side in the state's ``"pneg"``.
    ``n_groups`` random unit effects are the state's ``"c"`` and
    ``"sigma_c"``; ``spatial`` ones follow a SAR over the units' weights,
    ``"lam_c"`` its parameter.
    """

    n: int
    k: int
    n_colors: int
    logdet_kind: str
    T: int = 1
    sar: bool = True
    logit: bool = True
    mixed: bool = False
    n_groups: int = 0
    spatial: bool = False
    store_latent: bool = False

    @property
    def effects(self) -> bool:
        return self.n_groups > 0


# ---------------------------------------------------------------------------
# The steps, in the sweep's order.  ``d`` is :func:`_data_arrays`'s arrays,
# ``st`` a chain's state.
# ---------------------------------------------------------------------------


def _lag(d, v):
    """``W v``.  Scatter-adds: on CPU they beat sorted segment sums here."""
    return jnp.zeros(v.size).at[d["rows"]].add(d["vals"] * v[d["cols"]])


def _unit_lag(d, v):
    """The units' own weights applied to a value per unit."""
    return jnp.zeros(v.size).at[d["g_rows"]].add(d["g_vals"] * v[d["g_cols"]])


def _precisions(st):
    """The disturbances' precisions, from the Kolmogorov scales ``m``."""
    return 1.0 / (st["m"] * st["m"])


def _utilities_step(spec, d, st, offset, k_side, k_tail):
    """The utilities, a color class at a time; returns the disturbances with them."""
    n, par, ystar = spec.n, st["par"], st["ystar"]
    p = _precisions(st)
    Xb = d["X"] @ st["beta"] + offset
    if spec.sar:
        eps = ystar - par * _lag(d, ystar) - Xb
    else:
        eps = (ystar - Xb) - par * _lag(d, ystar - Xb)
    aval = d["colones"] - par * d["colw"]
    # Each utility is drawn once per sweep, so one uniform each suffices.
    u_all = jax.random.uniform(k_side, (n,))
    if spec.mixed:
        u_side = jax.random.uniform(jax.random.fold_in(k_side, 1), (n,))

    def color(c, carry):
        # A class's members read and move eps only on their columns of
        # A, which no other member's touch.
        ys, eps, pneg = carry
        idx = d["classes"][c]
        active = idx < n

        def take(a):
            # The padding index ``n`` is out of range: clip, then mask.
            return jnp.take(a, idx, axis=0, mode="clip")

        R, Av = take(d["colrows"]), take(aval)
        pAv = p[R] * Av
        qdiag = jnp.sum(pAv * Av, axis=1)
        x0 = take(ys)
        mean = x0 - jnp.sum(pAv * eps[R], axis=1) / qdiag
        sd = 1.0 / jnp.sqrt(qdiag)
        side = take(d["sign"])
        if spec.mixed:
            log_odds = log_ndtr(mean / sd) + take(d["logq"]) - log_ndtr(-mean / sd)
            p_neg = jax.nn.sigmoid(-log_odds)
            unknown = side == 0
            pneg = pneg.at[idx].set(jnp.where(unknown, p_neg, take(pneg)), mode="drop")
            side = jnp.where(unknown, jnp.where(take(u_side) < p_neg, -1.0, 1.0), side)
        # Standardized bound on the side of 0 that y fixes.
        a = -side * mean / sd
        z = _tn_standard(a, take(u_all), jax.random.fold_in(k_tail, c), active)
        x1 = mean + side * sd * z
        delta = jnp.where(active, x1 - x0, 0.0)
        eps = eps.at[R].add(Av * delta[:, None])
        return ys.at[idx].set(x1, mode="drop"), eps, pneg

    ystar, eps, pneg = jax.lax.fori_loop(
        0, spec.n_colors, color, (ystar, eps, st.get("pneg", jnp.zeros(n)))
    )
    st = st | {"ystar": ystar}
    return (st | {"pneg": pneg} if spec.mixed else st), eps


def _sar_regression(spec, d, st, offset, z):
    """The SAR's ``rho`` with ``beta`` integrated out, and ``beta`` given it.

    Returns ``log_density(rho)`` and ``conditional(rho)``, the Cholesky factor
    of the coefficients' precision and their mean.
    """
    X, p = d["X"], _precisions(st)
    # The response less its unit effects.
    yt = st["ystar"] - offset
    py, pz = p * yt, p * z
    L = jnp.linalg.cholesky(X.T @ (p[:, None] * X) + d["B0inv"])
    c0 = X.T @ py + d["B0inv_b0"]
    c1 = X.T @ pz
    Bc0, Bc1 = cho_solve((L, True), c0), cho_solve((L, True), c1)
    q00, q01, q11 = c0 @ Bc0, c0 @ Bc1, c1 @ Bc1
    yPy, yPz, zPz = yt @ py, yt @ pz, z @ pz
    logdet = jax_evaluator(spec.logdet_kind, spec.T)

    def log_density(r):
        return (
            logdet(r, d["logdet"])
            - d["level_shift"] * jnp.log1p(-r)
            - 0.5 * (yPy - 2.0 * r * yPz + r * r * zPz)
            + 0.5 * (q00 - 2.0 * r * q01 + r * r * q11)
        )

    return log_density, lambda r: (L, Bc0 - r * Bc1)


def _sem_regression(spec, d, st, offset, z):
    """The SEM's ``lam`` and ``beta``, as :func:`_sar_regression`."""
    X, WX, p = d["X"], d["WX"], _precisions(st)
    # The response less its unit effects, and its lag.
    yt = st["ystar"] - offset
    if spec.effects:
        z = z - _unit_lag(d, st["c"])[d["group"]]
    py, pz = p * yt, p * z
    G0 = X.T @ (p[:, None] * X)
    G1 = X.T @ (p[:, None] * WX)
    G1 = G1 + G1.T
    G2 = WX.T @ (p[:, None] * WX)
    h0, h1, h2 = X.T @ py, X.T @ pz + WX.T @ py, WX.T @ pz
    s0, s1, s2 = yt @ py, 2.0 * (yt @ pz), z @ pz
    logdet = jax_evaluator(spec.logdet_kind, spec.T)

    def blocks(lam):
        Binv = G0 - lam * G1 + lam * lam * G2 + d["B0inv"]
        rhs = h0 - lam * h1 + lam * lam * h2 + d["B0inv_b0"]
        return jnp.linalg.cholesky(Binv), rhs

    def log_density(lam):
        L, rhs = blocks(lam)
        w = solve_triangular(L, rhs, lower=True)
        return (
            logdet(lam, d["logdet"])
            - 0.5 * (s0 - lam * s1 + lam * lam * s2)
            + 0.5 * (w @ w)
            - jnp.sum(jnp.log(jnp.diag(L)))
        )

    def conditional(lam):
        L, rhs = blocks(lam)
        return L, cho_solve((L, True), rhs)

    return log_density, conditional


def _regression_step(spec, d, st, offset, z, k_par, k_beta, tuning):
    """The spatial parameter with ``beta`` integrated out, then ``beta``."""
    if spec.sar:
        log_density, conditional = _sar_regression(spec, d, st, offset, z)
    else:
        log_density, conditional = _sem_regression(spec, d, st, offset, z)
    width = st["slice_width"]
    par, _, left, right = jax_slice_sample_1d(
        log_density, st["par"], d["lo"], d["hi"], key=k_par, w=width, return_steps=True
    )
    width = adapt_slice_width(width, left, right, tuning)
    L, mean = conditional(par)
    noise = jax.random.normal(k_beta, (spec.k,))
    beta = mean + solve_triangular(L.T, noise, lower=False)
    return st | {"par": par, "beta": beta, "slice_width": width}


def _filtered_response(spec, d, st, z):
    """The disturbances plus the unit effects as the filter leaves them."""
    e = st["ystar"] - st["par"] * z - d["X"] @ st["beta"]
    return e if spec.sar else e + st["par"] * (d["WX"] @ st["beta"])


def _filtered_effects(spec, d, st):
    """The unit effects as the filter leaves them: ``c``, or the SEM's ``c - lam W c``."""
    c = st["c"] if spec.sar else st["c"] - st["par"] * _unit_lag(d, st["c"])
    return c[d["group"]]


def _unit_effects_step(spec, d, st, z, key, tuning):
    """The unit effects given the scales, then (``spatial``) ``lam_c``, then their sd."""
    G, grp, mu, sig = spec.n_groups, d["group"], d["c_mu"], st["sigma_c"]
    p = _precisions(st)
    e = _filtered_response(spec, d, st, z)
    dpd = jax.ops.segment_sum(p, grp, num_segments=G)
    pe = jax.ops.segment_sum(p * e, grp, num_segments=G)
    k_c = jax.random.fold_in(key, 1)
    if spec.spatial or not spec.sar:
        lam_c = st["lam_c"] if spec.spatial else 0.0
        par = None if spec.sar else st["par"]
        c = joint_effects_draw(d, lam_c, sig**2, mu, dpd, pe, k_c, par)
    else:
        prec = dpd + 1.0 / sig**2
        noise = jax.random.normal(k_c, (G,)) / jnp.sqrt(prec)
        c = (pe + mu / sig**2) / prec + noise
    st = st | {"c": c}
    if spec.spatial:
        st, ss = _effects_lam_step(spec, d, st, jax.random.fold_in(key, 4), tuning)
    else:
        ss = jnp.sum((c - mu) ** 2)
    sd = effects_sd_draw(sig, ss, G, d["c_scale"], jax.random.fold_in(key, 2))
    return st | {"sigma_c": sd}


def _effects_lam_step(spec, d, st, key, tuning):
    """The spatial unit effects' ``lam_c``, and their sum of squares once filtered."""
    dc = st["c"] - d["c_mu"]
    wd = _unit_lag(d, dc)
    dd, dw, ww = dc @ dc, dc @ wd, wd @ wd
    s2 = st["sigma_c"] ** 2
    logdet = jax_evaluator(spec.logdet_kind)

    def log_density(r):
        return logdet(r, d["logdet"]) - 0.5 * (dd - 2.0 * r * dw + r * r * ww) / s2

    lam, _, left, right = jax_slice_sample_1d(
        log_density,
        st["lam_c"],
        d["lam_lo"],
        d["lam_hi"],
        key=key,
        w=st["width_c"],
        return_steps=True,
    )
    width = adapt_slice_width(st["width_c"], left, right, tuning)
    u = dc - lam * wd
    return st | {"lam_c": lam, "width_c": width}, u @ u


def _scale_step(spec, d, st, z, key):
    """The scale move (see :mod:`._core`): ``(y*, beta, c) -> g (y*, beta, c)``."""
    b0, B0inv = d["b0"], d["B0inv"]
    beta, ystar = st["beta"], st["ystar"]
    e = _filtered_response(spec, d, st, z)
    if spec.effects:
        e = e - _filtered_effects(spec, d, st)
    epe = e @ (_precisions(st) * e)
    dim = spec.n + spec.k + spec.n_groups

    def effects_quad(c):
        """The effects' prior quadratic ``(c - mu)' B'B (c - mu) / sigma^2``."""
        dc = c - d["c_mu"]
        if spec.spatial:
            dc = dc - st["lam_c"] * _unit_lag(d, dc)
        return dc @ dc / st["sigma_c"] ** 2

    def gamma_draw():
        Q = epe + beta @ B0inv @ beta
        if spec.effects:
            Q = Q + effects_quad(st["c"])
        return jnp.sqrt(2.0 * jax.random.gamma(key, 0.5 * dim) / Q)

    def slice_draw():
        def logp(lg):
            g = jnp.exp(lg)
            r = g * beta - b0
            v = dim * lg - 0.5 * g * g * epe - 0.5 * r @ B0inv @ r
            return v - 0.5 * effects_quad(g * st["c"]) if spec.effects else v

        lg, _ = jax_slice_sample_1d(
            logp, 0.0, -10.0, 10.0, key=key, w=2.0 / jnp.sqrt(dim)
        )
        return jnp.exp(lg)

    g = jax.lax.cond(d["scale_gamma"], gamma_draw, slice_draw)
    st = st | {"ystar": ystar * g, "beta": beta * g}
    return st | {"c": st["c"] * g} if spec.effects else st


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, consts) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        _, k_y, k_tail, k_m, k_par, k_beta = jax.random.split(key, 6)
        offset = st["c"][d["group"]] if spec.effects else 0.0
        st, eps = _utilities_step(spec, d, st, offset, k_y, k_tail)
        if spec.logit:
            st = st | {"m": augax.ks_sample(eps, k_m)}
        z = _lag(d, st["ystar"])
        st = _regression_step(spec, d, st, offset, z, k_par, k_beta, tuning)
        if spec.effects:
            st = _unit_effects_step(spec, d, st, z, k_beta, tuning)
        st = _scale_step(spec, d, st, z, jax.random.fold_in(k_beta, 3))

        draws = {"rho" if spec.sar else "lam": st["par"], "beta": st["beta"]}
        if spec.effects:
            draws |= {"unit_effect": st["c"], "unit_effect_sd": st["sigma_c"]}
        if spec.spatial:
            draws["unit_effect_lam"] = st["lam_c"]
        if spec.store_latent:
            draws["latent"] = st["ystar"]
        return st, draws

    return sweep


def compiled_sweep(spec: Spec):
    """The sweep for ``spec``, compiled once per spec and data shape."""
    return cached_sweep(("binary", spec), lambda: _make_sweep(spec))


def run_chains_jax_binary(
    *,
    y,
    X,
    W,
    process,
    priors,
    logdet,
    draws,
    tune,
    thin=1,
    seeds,
    slice_width=0.4,
    store_latent=False,
    progressbar=False,
    probes=None,
    link="logit",
    T=1,
    unit_effects=None,
    level_shift=0.0,
):
    """Run the logit or probit chains in parallel threads; one dict per chain.

    ``store_latent`` adds the utilities at every kept draw, ``"latent"``.
    ``probes``, the :class:`~neighbayes._logdet._probe_check.WarmupProbes`
    ``logdet`` starts from, sizes the probe pool halfway through warmup.  A panel
    (``T`` > 1) takes ``y`` and ``X`` stacked time-first, one period's ``W`` and
    one period's log-determinant, and works on ``I_T ⊗ W``, whose
    log-determinant is ``T`` times that; ``unit_effects`` and ``level_shift`` are as
    :class:`._core.BinaryChain`'s, and the keys those of its ``draw``.
    """
    ensure_x64()
    n, k = X.shape
    T = int(T)
    W = W_period = sp.csr_matrix(W, dtype=np.float64)
    if T > 1:
        W = sp.kron(sp.identity(T, format="csr"), W, format="csr")
    fx = unit_effects
    n_groups = 0 if fx is None else int(fx.n_groups)
    spatial = fx is not None and fx.spatial
    data = _data_arrays(
        y,
        X,
        W,
        priors,
        logdet.jax_params(),
        unit_effects=fx,
        level_shift=level_shift,
        W_sem=W_period if fx is not None and process == "sem" else None,
    )
    sweep = compiled_sweep(
        Spec(
            n=n,
            k=k,
            n_colors=int(data["classes"].shape[0]),
            logdet_kind=logdet.kind,
            T=T,
            sar=process == "sar",
            logit=link == "logit",
            n_groups=n_groups,
            spatial=spatial,
            store_latent=store_latent,
        )
    )
    sign = np.asarray(data["sign"])
    m0 = np.sqrt(2.0 * np.pi) * np.log(2.0) if link == "logit" else 1.0
    start = {}
    if fx is not None:
        # The build's start: effects at their prior mean, sd at its scale.
        start = {
            "c": jnp.full(n_groups, float(fx.mu)),
            "sigma_c": jnp.float64(fx.sd_scale),
        }
        if spatial:
            lam_c = start_inside(0.0, fx.lam_lower, fx.lam_upper)
            start.update(lam_c=jnp.float64(lam_c), width_c=jnp.float64(slice_width))
    states = [
        {
            "par": jnp.float64(start_inside(0.0, priors.rho_lower, priors.rho_upper)),
            "beta": jnp.asarray(data["b0"]),
            "ystar": jnp.asarray(0.5 * sign),
            "m": jnp.full(n, m0),
            "slice_width": jnp.float64(slice_width),
            **start,
        }
        for _ in seeds
    ]
    name = "rho" if process == "sar" else "lam"
    _, traces = run_chains_chunked(
        sweep,
        states,
        seeds,
        tune=tune,
        draws=draws,
        thin=thin,
        progressbar=progressbar,
        model_type=link,
        on_warmup_midpoint=None
        if probes is None
        else probe_midpoint([(probes, lambda t: t[name], lambda c: c["logdet"])]),
        consts=data,
    )
    return traces
