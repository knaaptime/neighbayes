r"""JAX chain of the Gaussian panels with random unit effects.

The sweep of :mod:`._core`, compiled, on the same reduced model
(:mod:`._model`).  Each value of the covariance parameters costs one CHOLMOD
factorization through :func:`sparsax.factor_solve`, which returns the solves,
the log-determinant and the effects' noise together, so the draw of the effects
needs no factor of its own.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.scipy.linalg import solve_triangular

from ..._jax_dispatch import ensure_x64
from ..._logdet import jax_evaluator
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import cached_sweep, probe_midpoint, run_chains_chunked
from . import _model as M


def _solve_lower(L, B):
    return solve_triangular(L, B, lower=True)


def _evaluate(spec, d, x, logdet, z):
    """The model at ``x``: the integrals, their log density, and ``N(0, P⁻¹)`` from ``z``."""
    v = M.values(spec, x, jnp)
    P, G = M.precision(spec, d, v), M.filtered(d["G"], v.par)
    if spec.sparse:
        import sparsax

        (PinvG, noise), logdet_P = sparsax.factor_solve(
            d["rows"],
            d["cols"],
            P,
            [(G, sparsax.MODE_A), (z, (sparsax.MODE_LT, sparsax.MODE_PT))],
            want_logdet=True,
        )
    else:
        PinvG, noise = G / P, z / jnp.sqrt(P)
        logdet_P = spec.N * jnp.log(P)
    fit = M.marginal(spec, d, v, PinvG, logdet_P, jnp, _solve_lower)
    log_density = M.log_likelihood(spec, v, x, fit, logdet, jnp)
    log_density = log_density + M.log_prior(spec, d, v, x, jnp)
    return {"x": x, "PinvG": PinvG, "noise": noise, "fit": fit}, log_density


def _covariance_step(spec, d, st, logdet, z, key):
    """``x`` with the effects and ``β`` integrated out, and the model where it lands."""
    k_z, k_nu, k_u = jax.random.split(key, 3)
    q = len(spec.names)
    u = M.to_free(st["x"], d, jnp)
    L = jnp.linalg.cholesky(st["cov"] + 1e-12 * jnp.eye(q))
    step = jax.random.normal(k_z, (q,))
    nu = M.PROPOSAL_NU
    t = step / jnp.sqrt(2.0 * jax.random.gamma(k_nu, 0.5 * nu) / nu)
    old = _solve_lower(L, u - st["mean"])
    fitted = st["count"] > M.WALK_SWEEPS
    u_new = jnp.where(fitted, st["mean"] + L @ t, u + (2.38 / jnp.sqrt(q)) * (L @ step))
    log_ratio = jnp.where(
        fitted,
        M.proposal_log_density(old, jnp) - M.proposal_log_density(t, jnp),
        0.0,
    )
    x_new, jac_new = M.from_free(u_new, d, jnp)
    _, jac = M.from_free(u, d, jnp)
    now, log_now = _evaluate(spec, d, st["x"], logdet, z)
    new, log_new = _evaluate(spec, d, x_new, logdet, z)
    accept = jnp.log(jax.random.uniform(k_u)) < log_ratio + (
        log_new - log_now + jac_new - jac
    )
    return jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, now)


def _make_sweep(spec: M.Spec, kind: str | None):
    """The sweep, ``(state, key, tuning, consts) -> (state, draws)``.

    ``kind`` is the log-determinant's :attr:`~neighbayes._logdet.Logdet.kind`.
    """
    at = {name: j for j, name in enumerate(spec.names)}
    evaluator = None if kind is None else jax_evaluator(kind)

    def sweep(st, key, tuning, d):
        keys = iter(jax.random.split(key, 9))
        widths = st["widths"]

        def logdet(r):
            return evaluator(r, d["logdet"])

        def logdet_effects(r):
            return evaluator(r, d["logdet_effects"])

        def slice_step(x, widths, name, log_density):
            j = at[name]
            value, _, left, right = jax_slice_sample_1d(
                log_density,
                x[j],
                d["lo"][j],
                d["hi"][j],
                key=next(keys),
                w=widths[j],
                return_steps=True,
            )
            width = adapt_slice_width(widths[j], left, right, tuning)
            return x.at[j].set(value), widths.at[j].set(width)

        # 1. The covariance parameters, the effects and beta integrated out.
        z = jax.random.normal(next(keys), (spec.N,))
        now = _covariance_step(spec, d, st, logdet, z, next(keys))
        x, fit = now["x"], now["fit"]
        s2 = jnp.exp(2.0 * x[at["log_sigma"]])

        # 2. A lag's rho.
        par, v = 0.0, jnp.ones(spec.lead + 1)
        if spec.process == "lag":
            q1, q2 = M.lag_quadratic(fit.R)
            x, widths = slice_step(
                x,
                widths,
                "par",
                lambda r: M.jacobian(spec, r, logdet, jnp) + r * (q1 + r * q2),
            )
            par = x[at["par"]]
            v = v.at[2].set(-par)
        # 3. beta, then the effects.
        noise = jax.random.normal(next(keys), (spec.k,))
        beta = solve_triangular(fit.L.T, fit.H @ v + noise, lower=False)
        coef = M.coefficients(spec, par, beta, jnp)
        effects = (spec.T / s2) * (now["PinvG"] @ coef) + now["noise"]

        # 4. The scales and the filters' parameters given the effects and beta.
        lagged = _lag(d, effects) if spec.sparse else None
        terms = M.residual_terms(spec, d, coef, effects, lagged)
        par = x[at["par"]] if spec.process == "error" else 0.0
        shape = d["a"] + 0.5 * spec.N * spec.T
        s2 = (d["b"] + 0.5 * M.residual_ss(terms, par)) / jax.random.gamma(
            next(keys), shape
        )
        x = x.at[at["log_sigma"]].set(0.5 * jnp.log(s2))
        if spec.process == "error":
            x, widths = slice_step(
                x,
                widths,
                "par",
                lambda r: (
                    M.jacobian(spec, r, logdet, jnp)
                    - 0.5 * M.residual_ss(terms, r) / s2
                ),
            )
            par = x[at["par"]]
        own = M.effect_terms(effects, lagged if spec.spatial else None)
        lam = 0.0
        if spec.spatial:
            sd2 = jnp.exp(2.0 * x[at["log_sd"]])
            x, widths = slice_step(
                x,
                widths,
                "lam",
                lambda r: logdet_effects(r) - 0.5 * M.filtered(own, r) / sd2,
            )
            lam = x[at["lam"]]
        ss = M.filtered(own, lam)
        x, widths = slice_step(
            x,
            widths,
            "log_sd",
            lambda s: (
                -spec.N * s
                - 0.5 * ss * jnp.exp(-2.0 * s)
                + M.log_prior_sd(spec, d, s, jnp)
            ),
        )
        # The effects' sd again, the standardized effects held instead.
        before = x[at["log_sd"]]
        _, cross, square = (M.filtered(t, par) for t in terms)

        def rescaled(s):
            r = jnp.exp(s - before)
            fit = r * (cross - 0.5 * r * square) / s2
            return fit + M.log_prior_sd(spec, d, s, jnp)

        x, widths = slice_step(x, widths, "log_sd", rescaled)
        effects = effects * jnp.exp(x[at["log_sd"]] - before)

        adapted = M.adapt_proposal(
            st["mean"], st["cov"], st["count"], M.to_free(x, d, jnp)
        )
        held = (st["mean"], st["cov"], st["count"])
        mean, cov, count = jax.tree.map(
            lambda a, b: jnp.where(tuning, a, b), adapted, held
        )
        draws = {
            "beta": beta,
            "sigma": jnp.sqrt(s2),
            "unit_effect": effects,
            "unit_effect_sd": jnp.exp(x[at["log_sd"]]),
        }
        if spec.process:
            draws["rho" if spec.process == "lag" else "lam"] = x[at["par"]]
        if spec.spatial:
            draws["unit_effect_lam"] = lam
        state = {"x": x, "widths": widths, "mean": mean, "cov": cov, "count": count}
        return state, draws

    return sweep


def _lag(d, v):
    """``W v``."""
    return jax.ops.segment_sum(
        d["W_vals"] * v[d["W_cols"]], d["W_rows"], num_segments=v.shape[0]
    )


def _consts(spec, data, pattern, W, logdet) -> dict:
    """``data`` on the device, with ``P``'s upper triangle and ``W`` as triplets."""
    data = dict(data)
    out = {}
    if spec.sparse:
        rows = pattern.indices
        cols = np.repeat(np.arange(spec.N), np.diff(pattern.indptr))
        up = rows <= cols
        data["F"] = tuple(a[up] for a in data["F"])
        data["C"] = tuple(a[up] for a in data["C"])
        coo = sp.csr_matrix(W, dtype=np.float64).tocoo()
        out = {
            "rows": jnp.asarray(rows[up], dtype=jnp.int32),
            "cols": jnp.asarray(cols[up], dtype=jnp.int32),
            "W_rows": jnp.asarray(coo.row, dtype=jnp.int32),
            "W_cols": jnp.asarray(coo.col, dtype=jnp.int32),
            "W_vals": jnp.asarray(coo.data, dtype=jnp.float64),
        }
    if logdet is not None:
        # Apart, since the probe check replaces each parameter's own leaves.
        out["logdet"] = logdet.jax_params()
        out["logdet_effects"] = logdet.jax_params()
    return out | jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), data)


def run_panel_jax(
    spec: M.Spec,
    data: dict,
    pattern,
    W,
    x0,
    logdet,
    *,
    seeds,
    draws,
    tune,
    thin=1,
    probes=None,
    progressbar=True,
    model_type="panel",
) -> list[dict]:
    """Each chain's draws, by the names of :meth:`._core.PanelChain.draw`.

    ``logdet`` is one period's :class:`~neighbayes._logdet.Logdet`, or ``None``
    without a spatial parameter; ``probes`` sizes a stochastic one's probe pool
    halfway through warmup.
    """
    ensure_x64()
    q = len(spec.names)
    consts = _consts(spec, data, pattern, W, logdet)
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    first = {
        "x": x0,
        "widths": jnp.array([0.1 if n.startswith("log") else 0.2 for n in spec.names]),
        "mean": M.to_free(x0, consts, jnp),
        "cov": 0.01 * jnp.eye(q),
        "count": jnp.float64(0.0),
    }
    midpoint = None
    if probes is not None:
        arms = []
        if spec.process:
            name = "rho" if spec.process == "lag" else "lam"
            arms.append((probes, lambda t: t[name], lambda c: c["logdet"]))
        if spec.spatial:
            arms.append(
                (probes, lambda t: t["unit_effect_lam"], lambda c: c["logdet_effects"])
            )
        midpoint = probe_midpoint(arms)
    kind = None if logdet is None else logdet.kind
    _, traces = run_chains_chunked(
        cached_sweep(("panel", spec, kind), lambda: _make_sweep(spec, kind)),
        [first] * len(seeds),
        seeds,
        draws=draws,
        tune=tune,
        thin=thin,
        consts=consts,
        on_warmup_midpoint=midpoint,
        progressbar=progressbar,
        model_type=model_type,
    )
    return traces
