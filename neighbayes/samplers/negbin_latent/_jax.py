r"""JAX backend of the latent SAR and SEM negative binomial sampler (:mod:`._core`).

The same sweep, with the log-means updated by color class rather than one at a
time.  The conditional of :math:`\eta_i` touches the disturbances in the rows
of column ``i`` of :math:`A = I - \rho W`; log-means whose columns share no row
are conditionally independent, so the latent logit's coloring
(:func:`..binary_latent._jax.color_classes`) splits them into classes, each
drawn at once and the classes in turn.  A slice per lane would run as long as
the slowest lane of its class, so a class is drawn instead by independence
Metropolis–Hastings from a two-component *t* mixture at each conditional's
mode (:func:`_eta_mh`), in a fixed number of passes.  The filter solves are
BiCGSTAB from the nearby solution at hand, falling back on the sparse LU should
one stall; products with :math:`W` are gathers from its padded rows, which on
CPU beat scatter-adds.

Step 8's solves on the zero counts' sites run on the whole stack, the filter
masked to those sites and the identity elsewhere, and its
:math:`\log|A_{ZZ}|` is a Chebyshev series of fixed order
(:func:`_zero_logdet_series`), so that the compiled sweep does not depend on
which counts are zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.scipy.linalg import solve_triangular
from jax.scipy.sparse.linalg import bicgstab, cg
from jax.scipy.special import digamma, gammaln, polygamma

from ..._jax_dispatch import ensure_x64
from ..._logdet import ChebyshevLogdet, jax_evaluator
from ..._logdet._chebyshev import chebyshev_coeffs_dct1, chebyshev_gauss_nodes
from .._utils._beta_prior import priors_precision
from .._utils._jax_slice import (
    adapt_slice_width,
    jax_slice_along,
    jax_slice_sample_1d,
)
from .._utils._jax_utils import cached_sweep, probe_midpoint, run_chains_chunked
from .._utils._latent_loglik import POISSON, TRUNCATED, UNOBSERVED
from .._utils._sparsax_lu import sar_lu
from .._utils._sparse_solve import _symmetrizing_diagonal
from ..binary_latent._jax import (
    class_table,
    color_classes,
    column_table,
    unit_sd_draw,
)
from ._core import (
    _BETA_DF,
    _JOINT_FD_STEP,
    _JOINT_MAX_SHRINKS,
    _JOINT_MAX_STEPS,
    _JOINT_WIDTH,
    _PAR_ACCEPT,
    _SOLVE_MAXITER,
    _SOLVE_RTOL,
    initial_state,
    joint_axes,
    zero_set_logdet,
)
from ._core import _lag as _lag_numpy

#: Order of the Chebyshev series of step 8's ``log|I - rho W_ZZ|``.
_ZERO_LOGDET_ORDER = 128


def _zero_logdet_series(fn, lo, hi):
    """``fn``, step 8's ``log|I - rho W_ZZ|``, as Chebyshev coefficients on ``[lo, hi]``."""
    nodes, _ = chebyshev_gauss_nodes(_ZERO_LOGDET_ORDER, lo, hi)
    coeffs = chebyshev_coeffs_dct1(np.array([fn(r) for r in nodes]))
    return jnp.asarray(coeffs), jnp.float64(lo), jnp.float64(hi)


def _row_table(W):
    """``W``'s rows as padded ``(cols, vals)`` tables, for products by gather."""
    W = sp.csr_matrix(W)
    n = W.shape[0]
    counts = np.diff(W.indptr)
    row = np.repeat(np.arange(n), counts)
    pos = np.arange(W.indices.size) - np.repeat(W.indptr[:-1], counts)
    shape = (n, int(counts.max()))
    C, V = np.zeros(shape, np.int32), np.zeros(shape)
    C[row, pos], V[row, pos] = W.indices, W.data
    return C, V


def _latent_data(
    y,
    X,
    W,
    priors,
    ld_params,
    sparse_arrays,
    T=1,
    unit_effects=None,
    kind=None,
    level_shift=0.0,
    zero_logdet=None,
    offset=None,
):
    """The read-only arrays every chain's sweep takes (``consts``).

    ``kind`` is what each count observes, :data:`POISSON` by default;
    ``level_shift``, ``zero_logdet`` and ``offset`` as
    :class:`._core.LatentNegBinChain`.
    """
    W = sp.csr_matrix(W, dtype=np.float64)
    nT, k = X.shape
    n = nT // T
    WX = _lag_numpy(W, X.reshape(T, n, k)).reshape(nT, k)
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
    b0, B0inv, _ = priors_precision(priors, k)
    R, O, V = column_table(W)
    Wc, Wv = _row_table(W)
    # A W similar to a symmetric matrix by D^{1/2} gets that matrix's values
    # on its own pattern, for the filter solves (see :func:`_solve_filter`).
    dsym = _symmetrizing_diagonal(sp.csc_matrix(W))
    if dsym is not None:
        sq = np.sqrt(dsym)
        sym = {"sqd": jnp.asarray(sq), "Wsym": jnp.asarray(sq[:, None] * Wv / sq[Wc])}
    else:
        sym = {}
    zero = np.asarray(y).reshape(T, n) == 0
    lo, hi = float(priors.rho_lower), float(priors.rho_upper)
    if zero_logdet is None:
        zero_logdet = zero_set_logdet(W, zero, None, lo, hi)
    _, level = joint_axes(X, priors.alpha_fixed is not None)
    return {
        **effects,
        **sym,
        "zmask": jnp.asarray(zero, dtype=jnp.float64),
        "level": jnp.asarray(level),
        "zero_logdet": _zero_logdet_series(zero_logdet, lo, hi),
        "y": jnp.asarray(y, dtype=jnp.float64).reshape(T, n),
        "kind": jnp.asarray(
            np.full(nT, POISSON) if kind is None else kind, dtype=jnp.int32
        ).reshape(T, n),
        "X": jnp.asarray(X, dtype=jnp.float64),
        "WX": jnp.asarray(WX),
        "XtXiXt": jnp.asarray(np.linalg.solve(X.T @ X, X.T)),
        "G0": jnp.asarray(X.T @ X),
        "G1": jnp.asarray(X.T @ WX + WX.T @ X),
        "G2": jnp.asarray(WX.T @ WX),
        "Wcols": jnp.asarray(Wc),
        "Wvals": jnp.asarray(Wv),
        "colrows": jnp.asarray(R),
        "colones": jnp.asarray(O),
        "colw": jnp.asarray(V),
        "classes": jnp.asarray(class_table(color_classes(W))),
        "b0": jnp.asarray(b0),
        "B0inv": jnp.asarray(B0inv),
        "lo": jnp.float64(priors.rho_lower),
        "hi": jnp.float64(priors.rho_upper),
        "alpha_nu": jnp.float64(priors.alpha_nu),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "logdet": ld_params,
        "level_shift": jnp.float64(level_shift),
        "sparse": sparse_arrays,
        # Added to the count's log mean outside the filter.
        "off": jnp.asarray(
            np.zeros((T, n))
            if offset is None
            else np.asarray(offset, dtype=np.float64).reshape(T, n)
        ),
    }


#: Newton steps to the mode of a log-mean's conditional, and the largest step.
_ETA_NEWTON = 3
_ETA_NEWTON_MAX_STEP = 5.0
#: Floor of the slope whose inverse scales the wide proposal component.
_ETA_MIN_SLOPE = 1e-3


def _obs_terms(t, y, kind):
    """``log p(y | eta = t) + log y!``, its score and negative Hessian, by kind.

    The truncated count's score is ``y - g``, ``g = λ / (1 - e^{-λ})`` its
    mean, and its negative Hessian ``λ g'(λ)``, by series at small ``λ``.
    """
    et = jnp.exp(t)
    small = et < 1e-2
    q = -jnp.expm1(-et)
    qs = jnp.where(small, 1.0, q)
    g = jnp.where(small, 1.0 + et / 2.0 + et * et / 12.0, et / qs)
    dg = jnp.where(
        small, et * (0.5 + et / 6.0), et * (qs - et * jnp.exp(-et)) / (qs * qs)
    )
    far = t < -30.0
    log_pos = jnp.where(far, t - 0.5 * et, jnp.log(jnp.where(far, 1.0, q)))
    trunc, on = kind == TRUNCATED, kind != UNOBSERVED
    value = y * t - et - jnp.where(trunc, log_pos, 0.0)
    score = y - jnp.where(trunc, g, et)
    info = jnp.where(trunc, dg, et)
    return (
        jnp.where(on, value, 0.0),
        jnp.where(on, score, 0.0),
        jnp.where(on, info, 0.0),
    )


def _eta_mh(x0, yi, ki, e, Av, alpha, key, active, oi=0.0):
    """Independence MH for the log-means of one color class.

    ``e`` are the disturbances in the rows of each lane's column of ``A`` and
    ``Av`` that column's values.  The proposal is an equal mixture of two *t*'s
    with 2 degrees of freedom at the conditional mode, drawn by inversion: one
    scaled by the curvature there, one by ``1 / s``, ``s = y + alpha sum(Av)``
    the conditional's slope where every disturbance sits in its left tail.  At
    small ``alpha`` a zero count's conditional is nearly flat for tens of units
    below its mode, beyond the curvature's reach, and the second component
    covers that range.  Newton starts from the precision-weighted mean of the
    terms' own modes (the Poisson's at ``log(y + 1/2)``, each disturbance's at
    zero), which, like the steps, involves the other log-means only, so the
    proposal does not depend on the current value.  Lanes outside ``active``
    keep it.
    """
    rest = e - Av * x0[:, None]

    def f(t):
        ee = rest + Av * t[:, None]
        return _obs_terms(t + oi, yi, ki)[0] + alpha * jnp.sum(ee - jnp.exp(ee), axis=1)

    def grad_hess(t):
        ee = jnp.exp(rest + Av * t[:, None])
        _, score, info = _obs_terms(t + oi, yi, ki)
        return (
            score + alpha * jnp.sum(Av * (1.0 - ee), axis=1),
            info + alpha * jnp.sum(Av * Av * ee, axis=1),
        )

    # An unobserved count's term carries no weight.
    yp = yi + 0.5
    wp = jnp.where(ki != UNOBSERVED, yp, 0.0)
    t = (wp * (jnp.log(yp) - oi) - alpha * jnp.sum(Av * rest, axis=1)) / (
        wp + alpha * jnp.sum(Av * Av, axis=1)
    )
    for _ in range(_ETA_NEWTON):
        g, h = grad_hess(t)
        t = t + jnp.clip(g / h, -_ETA_NEWTON_MAX_STEP, _ETA_NEWTON_MAX_STEP)
    sd = 1.0 / jnp.sqrt(grad_hess(t)[1])
    slope = jnp.where(ki != UNOBSERVED, yi, 0.0) + alpha * jnp.sum(Av, axis=1)
    wide = jnp.maximum(sd, 1.0 / jnp.maximum(slope, _ETA_MIN_SLOPE))

    def logq(x):
        def log_t(s):
            z = (x - t) / s
            return -1.5 * jnp.log1p(0.5 * z * z) - jnp.log(s)

        return jnp.logaddexp(log_t(sd), log_t(wide))

    k_pick, k_prop, k_acc = jax.random.split(key, 3)
    scale = jnp.where(jax.random.uniform(k_pick, x0.shape) < 0.5, sd, wide)
    u = jax.random.uniform(k_prop, x0.shape, minval=1e-12, maxval=1.0 - 1e-12)
    prop = t + scale * (2.0 * u - 1.0) / jnp.sqrt(2.0 * u * (1.0 - u))
    log_ratio = f(prop) - f(x0) + logq(x0) - logq(prop)
    accept = active & (jnp.log(jax.random.uniform(k_acc, x0.shape)) < log_ratio)
    return jnp.where(accept, prop, x0)


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``consts``.

    ``axes`` are step 8's, from :func:`._core.joint_axes`.
    """

    n: int
    k: int
    T: int
    sar: bool
    n_colors: int
    n_groups: int
    axes: tuple[int, ...]
    alpha_fixed: bool
    row_std: bool
    store_latent: bool
    logdet_kind: str
    lu_solve: Callable

    @property
    def n_obs(self) -> int:
        return self.n * self.T

    @property
    def effects(self) -> bool:
        return self.n_groups > 0


# ---------------------------------------------------------------------------
# The model's pieces.  ``d`` is :func:`_latent_data`'s arrays, ``st`` a chain's
# state (:func:`start_state`); stacks are ``(T, n)``.
# ---------------------------------------------------------------------------


def _lag(d, v):
    """``W`` applied to each period's row of ``v``."""
    return jnp.sum(d["Wvals"] * v[..., d["Wcols"]], axis=-1)


def _xb(spec, d, beta):
    """``X beta`` on the stack."""
    return (d["X"] @ beta).reshape(spec.T, spec.n)


def _unit_effects(spec, d, st):
    """The unit effects on the stack, 0 without any."""
    return st["c"][d["group"]].reshape(spec.T, spec.n) if spec.effects else 0.0


def _logdet(spec, d, r):
    """The stack's ``log|I - r W|``, ``T`` times one period's."""
    return jax_evaluator(spec.logdet_kind, spec.T)(r, d["logdet"])


def _log_counts(d, eta):
    """The counts' log-likelihood at ``eta``, each by its kind."""
    return jnp.sum(_obs_terms(eta + d["off"], d["y"], d["kind"])[0])


def _gamma_stat(e):
    return jnp.sum(e - jnp.exp(e))


def _gamma_moments(a):
    """Mean and sd of ``log gamma``, ``gamma ~ Gamma(a, a)``."""
    return digamma(a) - jnp.log(a), jnp.sqrt(polygamma(1, a))


def _alpha_density(spec, d, stat, la):
    """Log density of ``log alpha`` given ``stat``, the disturbances' :func:`_gamma_stat`."""
    nu, sig = d["alpha_nu"], d["alpha_sigma"]
    a = jnp.exp(la)
    return (
        spec.n_obs * (a * la - gammaln(a))
        + a * stat
        - 0.5 * (nu + 1.0) * jnp.log1p(a * a / (nu * sig * sig))
        + la
    )


def _solve_filter(spec, d, r, b, x0, mask=None):
    """``A(r)^{-1}`` applied to each period of ``b``, from the nearby solution ``x0``.

    A ``W`` with a symmetric ``D^{1/2} W D^{-1/2}`` is solved by CG on
    ``D^{1/2} A D^{-1/2}``, positive definite inside the stationary interval: a
    quarter cheaper than BiCGSTAB per solve, which tells as ``|rho|`` and the
    iteration count grow.  Any other ``W`` by BiCGSTAB.  A solve that misses
    its tolerance falls back on the sparse LU.  ``mask``, 0/1 like ``b``, keeps
    ``W``'s rows and columns at its ones, the identity elsewhere (step 8).
    """
    vals = d["Wsym"] if "sqd" in d else d["Wvals"]

    def A(v):
        if mask is None:
            return v - r * jnp.sum(vals * v[..., d["Wcols"]], axis=-1)
        return v - r * (mask * jnp.sum(vals * (mask * v)[..., d["Wcols"]], axis=-1))

    if "sqd" in d:
        sq = d["sqd"]
        rhs = sq * b
        v, _ = cg(A, rhs, x0=sq * x0, tol=_SOLVE_RTOL, maxiter=_SOLVE_MAXITER)
        x = v / sq
    else:
        rhs = b
        v, _ = bicgstab(A, b, x0=x0, tol=_SOLVE_RTOL, maxiter=_SOLVE_MAXITER)
        x = v
    ok = jnp.linalg.norm(rhs - A(v)) <= 100.0 * _SOLVE_RTOL * jnp.linalg.norm(rhs)

    sparse = d["sparse"]
    Ai, Aj = sparse["Ai"], sparse["Aj"]
    if mask is None:
        Ax = sparse["eye"] - r * sparse["w"]
        by_lu = jax.vmap(lambda bb: spec.lu_solve(Ai, Aj, Ax, bb))
        return jax.lax.cond(ok, lambda: x, lambda: by_lu(b))
    Ax = sparse["eye"] - r * sparse["w"] * mask[:, Ai] * mask[:, Aj]
    by_lu = jax.vmap(lambda aa, bb: spec.lu_solve(Ai, Aj, aa, bb))
    return jax.lax.cond(ok, lambda: x, lambda: by_lu(Ax, b))


# ---------------------------------------------------------------------------
# The steps, numbered as in :mod:`._core`
# ---------------------------------------------------------------------------


def _log_means_step(spec, d, st, key):
    """1. The log-means, by color class, every period at once."""
    T, n = spec.T, spec.n
    par, eta = st["par"], st["eta"]
    Xb = _xb(spec, d, st["beta"])
    if spec.sar:
        eps = eta - par * _lag(d, eta) - Xb - _unit_effects(spec, d, st)
    else:
        eps = (eta - Xb) - par * _lag(d, eta - Xb)
    aval = d["colones"] - par * d["colw"]

    def color(c, carry):
        eta, eps = carry
        idx = d["classes"][c]
        active = jnp.broadcast_to(idx < n, (T, idx.size))

        def take(a, axis=-1):
            # The padding index ``n`` is out of range: clip, then mask.
            return jnp.take(a, idx, axis=axis, mode="clip")

        x0 = take(eta)
        R, Av = take(d["colrows"], 0), take(aval, 0)
        e = eps[:, R]
        x1 = _eta_mh(
            x0.reshape(-1),
            take(d["y"]).reshape(-1),
            take(d["kind"]).reshape(-1),
            e.reshape(-1, R.shape[1]),
            jnp.broadcast_to(Av, e.shape).reshape(-1, R.shape[1]),
            st["alpha"],
            jax.random.fold_in(key, c),
            active.reshape(-1),
            take(d["off"]).reshape(-1),
        ).reshape(T, -1)
        delta = jnp.where(active, x1 - x0, 0.0)
        eps = eps.at[:, R].add(Av * delta[:, :, None])
        return eta.at[:, idx].set(x1, mode="drop"), eps

    eta, _ = jax.lax.fori_loop(0, spec.n_colors, color, (eta, eps))
    return st | {"eta": eta}


def _spatial_step(spec, d, st, Weta, key, tuning):
    """2. The spatial parameter given eta, ``beta`` moving along with it.

    ``at(r)`` is ``beta`` at the value ``r``.
    """
    X, WX, b0, B0inv = d["X"], d["WX"], d["b0"], d["B0inv"]
    par, beta, alpha = st["par"], st["beta"], st["alpha"]
    Wev = Weta.ravel()
    if spec.sar:
        g = d["XtXiXt"] @ Wev
        u = beta + par * g
        e0 = (st["eta"] - _unit_effects(spec, d, st)).ravel() - X @ u
        dv = Wev - X @ g

        def at(r):
            return u - r * g

        def log_density(r):
            b = at(r) - b0
            return (
                _logdet(spec, d, r)
                - d["level_shift"] * jnp.log1p(-r)
                + alpha * _gamma_stat(e0 - r * dv)
                - 0.5 * b @ B0inv @ b
            )
    else:
        m = _gamma_moments(alpha)[0]
        ev = st["eta"].ravel()
        h0 = X.T @ (ev - m)
        h1 = X.T @ Wev + WX.T @ (ev - m)
        h2 = WX.T @ Wev

        def bhat(lam):
            return jnp.linalg.solve(
                d["G0"] - lam * d["G1"] + lam * lam * d["G2"],
                h0 - lam * h1 + lam * lam * h2,
            )

        u = beta - bhat(par)

        def at(lam):
            return u + bhat(lam)

        def log_density(lam):
            b = at(lam)
            e = ev - lam * Wev - (X - lam * WX) @ b
            return (
                _logdet(spec, d, lam)
                + alpha * _gamma_stat(e)
                - 0.5 * (b - b0) @ B0inv @ (b - b0)
            )

    width = st["slice_width"]
    par, _, left, right = jax_slice_sample_1d(
        log_density, par, d["lo"], d["hi"], key=key, w=width, return_steps=True
    )
    width = adapt_slice_width(width, left, right, tuning)
    return st | {"par": par, "beta": at(par), "slice_width": width}


def _beta_mode(logp, b, c, Z, alpha, b0, B0inv):
    """Mode of step 3's ``logp`` by Newton with step halving, and the Hessian there."""

    def hessian(ee):
        return alpha * (Z.T * ee) @ Z + B0inv

    def newton(carry):
        b, lp, i, _ = carry
        ee = jnp.exp(c - Z @ b)
        grad = alpha * (Z.T @ (ee - 1.0)) - B0inv @ (b - b0)
        step = jnp.linalg.solve(hessian(ee), grad)

        def halve(h):
            t = 0.5 * h[0]
            cand = b + t * step
            return t, cand, logp(cand)

        _, cand, lc = jax.lax.while_loop(
            lambda h: (h[2] < lp) & (h[0] >= 1e-6),
            halve,
            (1.0, b + step, logp(b + step)),
        )
        return cand, lc, i + 1, lp

    def unconverged(carry):
        _, lp, i, lp_old = carry
        return (i < 20) & (jnp.abs(lp - lp_old) > 1e-10 * (1.0 + jnp.abs(lp)))

    lp = logp(b)
    mode = jax.lax.while_loop(unconverged, newton, (b, lp, 0, lp + 1.0))[0]
    return mode, hessian(jnp.exp(c - Z @ mode))


def _beta_step(spec, d, st, Weta, key):
    """3. ``beta``, by independence MH from a *t* at the Laplace approximation.

    Returns the state and the disturbances it leaves.
    """
    k, b0, B0inv = spec.k, d["b0"], d["B0inv"]
    par, beta, alpha = st["par"], st["beta"], st["alpha"]
    c = (st["eta"] - par * Weta - _unit_effects(spec, d, st)).ravel()
    Z = d["X"] if spec.sar else d["X"] - par * d["WX"]

    def logp(x):
        r = x - b0
        return alpha * _gamma_stat(c - Z @ x) - 0.5 * r @ B0inv @ r

    m, s = _gamma_moments(alpha)
    start = jnp.linalg.solve(Z.T @ Z / s**2 + B0inv, Z.T @ (c - m) / s**2 + B0inv @ b0)
    mode, H = _beta_mode(logp, start, c, Z, alpha, b0, B0inv)
    L = jnp.linalg.cholesky(H)

    def logq(x):
        zz = L.T @ (x - mode)
        return -0.5 * (_BETA_DF + k) * jnp.log1p(zz @ zz / _BETA_DF)

    k_n, k_c, k_u = jax.random.split(key, 3)
    scale = jnp.sqrt(2.0 * jax.random.gamma(k_c, _BETA_DF / 2.0) / _BETA_DF)
    prop = mode + solve_triangular(L.T, jax.random.normal(k_n, (k,)), lower=False) / (
        scale
    )
    log_ratio = logp(prop) - logp(beta) + logq(beta) - logq(prop)
    beta = jnp.where(jnp.log(jax.random.uniform(k_u)) < log_ratio, prop, beta)
    return st | {"beta": beta}, c - Z @ beta


def _unit_effects_step(spec, d, st, eps, key):
    """7. The unit effects, by independence MH from a *t* at each one's mode."""
    G, grp, mu = spec.n_groups, d["group"], d["c_mu"]
    alpha, c = st["alpha"], st["c"]
    prec = 1.0 / st["sigma_c"] ** 2
    base = eps + c[grp]

    def by_group(v):
        return jax.ops.segment_sum(v, grp, num_segments=G)

    count, S, B = by_group(jnp.ones_like(base)), by_group(jnp.exp(base)), by_group(base)

    def logp(x):
        return alpha * (B - count * x - jnp.exp(-x) * S) - 0.5 * prec * (x - mu) ** 2

    def newton(_, x):
        grad = alpha * (jnp.exp(-x) * S - count) - prec * (x - mu)
        hess = alpha * jnp.exp(-x) * S + prec
        return x + jnp.clip(grad / hess, -2.0, 2.0)

    mode = jax.lax.fori_loop(0, 30, newton, c)
    sd = 1.0 / jnp.sqrt(alpha * jnp.exp(-mode) * S + prec)

    def logq(x):
        z = (x - mode) / sd
        return -0.5 * (_BETA_DF + 1.0) * jnp.log1p(z * z / _BETA_DF)

    k_t, k_a = jax.random.split(key)
    prop = mode + sd * jax.random.t(k_t, _BETA_DF, (G,))
    log_ratio = logp(prop) - logp(c) + logq(c) - logq(prop)
    c = jnp.where(jnp.log(jax.random.uniform(k_a, (G,))) < log_ratio, prop, c)
    return st | {"c": c}, base - c[grp]


def _alpha_step(spec, d, st, eps, key):
    """4. ``alpha`` given the disturbances."""
    stat = _gamma_stat(eps)
    la, _ = jax_slice_sample_1d(
        lambda la: _alpha_density(spec, d, stat, la),
        jnp.log(st["alpha"]),
        -10.0,
        10.0,
        key=key,
        w=0.5,
    )
    return st | {"alpha": jnp.exp(la)}


def _alpha_interweave(spec, d, st, eps, key):
    """5. ``alpha`` with the standardized disturbances held."""
    par, alpha = st["par"], st["alpha"]
    ones = jnp.ones((spec.T, spec.n))
    if spec.row_std:
        s1 = ones / (1.0 - par)
    else:
        s1 = _solve_filter(spec, d, par, ones, st["s1"])
    Xb = _xb(spec, d, st["beta"])
    if spec.sar:
        sxb = _solve_filter(spec, d, par, Xb + _unit_effects(spec, d, st), st["sxb"])
    else:
        sxb = Xb
    m, s = _gamma_moments(alpha)
    z = ((eps - m) / s).reshape(spec.T, spec.n)
    dev = st["eta"] - sxb

    def move(la):
        """The disturbances, the log-means and the disturbances' sd at ``la``."""
        mm, ss = _gamma_moments(jnp.exp(la))
        ratio = ss / s
        return mm + ss * z, sxb + (mm - ratio * m) * s1 + ratio * dev, ss

    def log_density(la):
        e, eta, ss = move(la)
        return (
            _log_counts(d, eta)
            + _alpha_density(spec, d, _gamma_stat(e), la)
            + spec.n_obs * jnp.log(ss)
        )

    la, _ = jax_slice_sample_1d(
        log_density, jnp.log(alpha), -10.0, 10.0, key=key, w=0.5
    )
    return st | {"alpha": jnp.exp(la), "eta": move(la)[1], "sxb": sxb, "s1": s1}


def _spatial_interweave(spec, d, st, k_prop, k_acc, tuning):
    """6. The spatial parameter with the disturbances held: one random-walk proposal."""
    par, eta, step = st["par"], st["eta"], st["step"]
    # The log-means are base + cur, A(par) cur = xi held.
    if spec.sar:
        cur, base = eta, jnp.zeros((spec.T, spec.n))
    else:
        base = _xb(spec, d, st["beta"])
        cur = eta - base
    xi = cur - par * _lag(d, cur)
    prop = par + step * jax.random.normal(k_prop)
    inside = (prop > d["lo"]) & (prop < d["hi"])
    at = jnp.where(inside, prop, par)
    new = _solve_filter(spec, d, at, xi, cur)
    log_ratio = (
        _log_counts(d, base + new)
        - _log_counts(d, base + cur)
        + d["level_shift"] * (jnp.log1p(-par) - jnp.log1p(-at))
    )
    accepted = inside & (jnp.log(jax.random.uniform(k_acc)) < log_ratio)
    adapted = step * jnp.exp((accepted - _PAR_ACCEPT) / jnp.sqrt(st["it"] + 1.0))
    return st | {
        "par": jnp.where(accepted, prop, par),
        "eta": jnp.where(accepted, base + new, eta),
        "step": jnp.where(tuning, adapted, step),
    }


def _joint_target(spec, d, st):
    """Step 8's conditional and the point at hand.

    The log-means are held at the positive counts and the standardized
    disturbances at the zeros (see :mod:`._core`); the zeros' solve is masked
    to their sites.  Returns the point ``x`` on ``spec.axes``, ``read(x)``, its
    ``(rho, log alpha, level shift)``, and ``evaluate(x, start)``, the
    ``(log density, eta, zero-site solution)`` there, ``-inf`` outside the
    support, with ``start`` a nearby zero-site solution.
    """
    par, beta, alpha, eta = st["par"], st["beta"], st["alpha"], st["eta"]
    at_zero = d["zmask"]
    n_zero = jnp.sum(at_zero)
    log_alpha = jnp.log(alpha)
    free_alpha = 1 in spec.axes

    def systematic(xb):
        return xb + _unit_effects(spec, d, st) if spec.sar else jnp.zeros_like(xb)

    xb = _xb(spec, d, beta)
    u = eta if spec.sar else eta - xb
    m, s = _gamma_moments(alpha)
    z_held = at_zero * (u - par * _lag(d, u) - systematic(xb) - m) / s

    def read(x):
        full = [par, log_alpha, 0.0]
        for i, axis in enumerate(spec.axes):
            full[axis] = x[i]
        return full

    def evaluate(x, start):
        r, la, shift = read(x)
        inside = (r > d["lo"]) & (r < d["hi"])
        if free_alpha:
            inside = inside & (la > -10.0) & (la < 10.0)
        r = jnp.where(inside, r, par)
        la = jnp.where(inside, la, log_alpha)
        b = beta + shift * d["level"]
        xb = _xb(spec, d, b)
        o = systematic(xb)
        mm, ss = _gamma_moments(jnp.exp(la))
        up = (1.0 - at_zero) * (eta if spec.sar else eta - xb)
        ez = mm + ss * z_held
        rhs = at_zero * (o + ez + r * _lag(d, up))
        uz = _solve_filter(spec, d, r, rhs, start, mask=at_zero)
        u = up + at_zero * uz
        et = u if spec.sar else u + xb
        stat = _gamma_stat(jnp.where(at_zero > 0, ez, u - r * _lag(d, u) - o))
        rb = b - d["b0"]
        value = (
            jnp.sum(at_zero * _obs_terms(et + d["off"], d["y"], d["kind"])[0])
            + _logdet(spec, d, r)
            - d["level_shift"] * jnp.log1p(-r)
            - ChebyshevLogdet.jax_value(d["zero_logdet"], r)
            + n_zero * jnp.log(ss)
            + (_alpha_density(spec, d, stat, la) if free_alpha else alpha * stat)
            - 0.5 * rb @ d["B0inv"] @ rb
        )
        return jnp.where(inside, value, -jnp.inf), et, uz

    point = jnp.stack([[par, log_alpha, 0.0][axis] for axis in spec.axes])
    return point, read, evaluate


def _hessian_stencil(axes):
    """Four points per entry ``(i, j)`` of the Hessian on ``axes``, with weights."""
    h = _JOINT_FD_STEP[list(axes)]
    eye = np.eye(len(axes))
    stencil = [
        (i, j, a, b)
        for i in range(len(axes))
        for j in range(i, len(axes))
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
    ]
    points = [a * h[i] * eye[i] + b * h[j] * eye[j] for i, j, a, b in stencil]
    weights = [-a * b / (4 * h[i] * h[j]) for i, j, a, b in stencil]
    rows, cols = [e[0] for e in stencil], [e[1] for e in stencil]
    return tuple(jnp.asarray(np.array(v)) for v in (points, weights, rows, cols))


def _joint_directions(axes, evaluate, point, start, dirs, widths):
    """The eigenvectors of the Hessian at ``point`` and twice the sd along each.

    ``dirs`` and ``widths`` stand where it is not positive definite.
    """
    points, weights, rows, cols = _hessian_stencil(axes)
    dim = len(axes)

    def entry(m, carry):
        acc, start = carry
        f, _, start = evaluate(point + points[m], start)
        return acc.at[rows[m], cols[m]].add(weights[m] * f), start

    acc, start = jax.lax.fori_loop(
        0, len(points), entry, (jnp.zeros((dim, dim)), start)
    )
    H = acc + jnp.triu(acc, 1).T
    finite = jnp.all(jnp.isfinite(H))
    lam, V = jnp.linalg.eigh(jnp.where(finite, H, jnp.eye(dim)))
    ok = finite & (jnp.min(lam) > 0)
    fitted = 2.0 / jnp.sqrt(jnp.where(ok, lam, 1.0))
    return jnp.where(ok, V, dirs), jnp.where(ok, fitted, widths), start


def _joint_step(spec, d, st, key, tuning):
    """8. The spatial parameter, alpha and the level of ``X beta`` jointly."""
    point, read, evaluate = _joint_target(spec, d, st)
    dim = len(spec.axes)

    # The directions, re-estimated in warmup at sweeps 0, 1, 3, 7, ...
    it = st["it"].astype(jnp.int32)
    dirs, widths, start = jax.lax.cond(
        jnp.logical_and(tuning, (it & (it + 1)) == 0),
        lambda s, V, w: _joint_directions(spec.axes, evaluate, point, s, V, w),
        lambda s, V, w: (V, w, s),
        st["joint_start"],
        st["joint_dirs"],
        st["joint_widths"],
    )
    f, eta, start = evaluate(point, start)
    k_perm, k_dirs = jax.random.split(key)
    order = jax.random.permutation(k_perm, dim)

    def along(j, carry):
        """One slice along a direction, from the point at hand."""
        x, f, eta, start = carry
        v = dirs[:, order[j]]
        t, f, eta, start = jax_slice_along(
            lambda t, s: evaluate(x + t * v, s),
            f,
            eta,
            start,
            widths[order[j]],
            jax.random.fold_in(k_dirs, j),
            _JOINT_MAX_STEPS,
            _JOINT_MAX_SHRINKS,
        )
        return x + t * v, f, eta, start

    x, _, eta, start = jax.lax.fori_loop(0, dim, along, (point, f, eta, start))
    par, la, shift = read(x)
    return st | {
        "par": par,
        "alpha": jnp.exp(la) if 1 in spec.axes else st["alpha"],
        "beta": st["beta"] + shift * d["level"],
        "eta": eta,
        "joint_dirs": dirs,
        "joint_widths": widths,
        "joint_start": start,
    }


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, consts) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        keys = jax.random.split(key, 10)
        st = _log_means_step(spec, d, st, keys[0])
        Weta = _lag(d, st["eta"])
        st = _spatial_step(spec, d, st, Weta, keys[1], tuning)
        st, eps = _beta_step(spec, d, st, Weta, keys[2])
        if spec.effects:
            st, eps = _unit_effects_step(spec, d, st, eps, keys[7])
            ss = jnp.sum((st["c"] - d["c_mu"]) ** 2)
            sd = unit_sd_draw(st["sigma_c"], ss, spec.n_groups, d["c_scale"], keys[8])
            st = st | {"sigma_c": sd}
        if not spec.alpha_fixed:
            st = _alpha_step(spec, d, st, eps, keys[3])
            st = _alpha_interweave(spec, d, st, eps, keys[4])
        st = _spatial_interweave(spec, d, st, keys[5], keys[6], tuning)
        st = _joint_step(spec, d, st, keys[9], tuning)
        st = st | {"it": st["it"] + 1.0}

        draws = (st["par"], st["beta"], st["alpha"])
        if spec.effects:
            draws += (st["c"], st["sigma_c"])
        if spec.store_latent:
            draws += (st["eta"].ravel(),)
        return st, draws

    return sweep


def latent_sweep(
    data, X, W, priors, logdet, lu_solve, *, sar, T, n_groups, store_latent
):
    """The sweep for :func:`_latent_data`'s ``data``, compiled once per spec and shape."""
    alpha_fixed = priors.alpha_fixed is not None
    spec = Spec(
        n=X.shape[0] // T,
        k=X.shape[1],
        T=T,
        sar=sar,
        n_colors=int(data["classes"].shape[0]),
        n_groups=n_groups,
        axes=joint_axes(X, alpha_fixed)[0],
        alpha_fixed=alpha_fixed,
        row_std=bool(np.allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)),
        store_latent=store_latent,
        logdet_kind=logdet.kind,
        lu_solve=lu_solve,
    )
    return spec, cached_sweep(("negbin_latent", spec), lambda: _make_sweep(spec))


def start_state(y, X, T, priors, slice_width, unit_effects, axes, offset=None):
    """A chain's starting state, as :class:`._core.LatentNegBinChain` starts."""
    nT = X.shape[0]
    n = nT // T
    eta0, beta0, alpha0 = initial_state(
        np.asarray(y, dtype=np.float64), X, 0.0 if offset is None else offset
    )
    if priors.alpha_fixed is not None:
        alpha0 = float(priors.alpha_fixed)
    start = {
        "par": jnp.float64(0.0),
        "beta": jnp.asarray(beta0),
        "alpha": jnp.float64(alpha0),
        "eta": jnp.asarray(eta0).reshape(T, n),
        "sxb": jnp.asarray(X @ beta0).reshape(T, n),
        "s1": jnp.ones((T, n)),
        "step": jnp.float64(0.1),
        "slice_width": jnp.float64(slice_width),
        "it": jnp.float64(0.0),
        "joint_dirs": jnp.eye(len(axes)),
        "joint_widths": jnp.asarray(_JOINT_WIDTH[list(axes)]),
        "joint_start": jnp.zeros((T, n)),
    }
    if unit_effects is not None:
        start["c"] = jnp.zeros(unit_effects.n_groups)
        start["sigma_c"] = jnp.float64(unit_effects.sd_scale)
    return start


def run_chains_jax_latent_negbin(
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
    T=1,
    unit_effects=None,
    level_shift=0.0,
    zero_logdet=None,
    progressbar=False,
    probes=None,
    offset=None,
):
    """Run the latent-NB chains in parallel threads; one dict per chain.

    ``T``, ``unit_effects``, ``level_shift``, ``zero_logdet`` and ``offset`` as
    :class:`._core.LatentNegBinChain`; ``store_latent``
    adds the log-means at every kept draw, ``"latent"``.  ``probes``, the
    :class:`~neighbayes._logdet._probe_check.WarmupProbes` ``logdet`` starts
    from, sizes the probe pool halfway through warmup.
    """
    ensure_x64()
    if unit_effects is not None and process != "sar":
        raise NotImplementedError("Random unit effects are implemented for the SAR.")
    n_groups = 0 if unit_effects is None else int(unit_effects.n_groups)
    W = sp.csr_matrix(W, dtype=np.float64)
    lu_solve, sparse_arrays = sar_lu(W)
    data = _latent_data(
        y,
        X,
        W,
        priors,
        logdet.jax_params(),
        sparse_arrays,
        T,
        unit_effects,
        level_shift=level_shift,
        zero_logdet=zero_logdet,
        offset=offset,
    )
    spec, sweep = latent_sweep(
        data,
        X,
        W,
        priors,
        logdet,
        lu_solve,
        sar=process == "sar",
        T=T,
        n_groups=n_groups,
        store_latent=store_latent,
    )
    start = start_state(y, X, T, priors, slice_width, unit_effects, spec.axes, offset)
    states = [dict(start) for _ in seeds]
    warm = [jax.random.PRNGKey(int(s)) for s in seeds]
    draw = [jax.random.fold_in(jax.random.PRNGKey(int(s)), 1) for s in seeds]
    _, kept = run_chains_chunked(
        sweep,
        states,
        warm,
        draw,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="latent_negbin",
        on_warmup_midpoint=None
        if probes is None
        else probe_midpoint([(probes, lambda t: t[0], lambda c: c["logdet"])]),
        consts=data,
    )
    name = "rho" if process == "sar" else "lam"
    sl = slice(None, None, thin) if thin > 1 else slice(None)
    keys = (name, "beta", "alpha")
    if n_groups:
        keys = keys + ("unit_effect", "unit_effect_sd")
    keys = keys + ("latent",)
    return [
        {key: arr[c, sl] for key, arr in zip(keys, kept)} for c in range(len(seeds))
    ]
