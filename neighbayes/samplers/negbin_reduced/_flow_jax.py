r"""JAX port of the unrestricted flow NB Gibbs sampler (cross-section).

The system matrix on the ``N = n²`` flow lattice,

.. math::

    A(\rho_d, \rho_o, \rho_w) = I - \rho_d W_d - \rho_o W_o - \rho_w W_w,

is directed, so no Cholesky applies, and far too large to densify.  Its sparsity
pattern is the same at every ρ, so one symbolic analysis serves the run and
each solve only refactors the values (:func:`.._utils._sparsax_lu.sar_lu`).

The sweep is ω, then each ρ with β integrated out, then β and α, as in
:func:`._flow.run_chain_unrestricted`.  With the other two held fixed, one
ρ's filtered design ``(A − Δρ_k W_k)⁻¹X`` is a power series in ``Δρ_k``
(:func:`_krylov_basis`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln

from ..._jax_dispatch import ensure_x64
from .._utils._beta_prior import beta_prior_precision
from .._utils._jax_draws import dispersion_draw, gaussian_draw
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import cached_sweep, make_pg_draw, run_chains_chunked
from .._utils._sparsax_lu import bind_sar_solve, sar_lu, set_sparsax_lu_cache_size
from ..count_panel._filters import SERIES_DEGREE, SERIES_MAX_STEP
from ..negbin._core import _nb_loglik_pointwise

#: Share of the Krylov series' estimated radius of convergence it is used within.
_RADIUS_SAFETY = 0.6
#: No solve is asked for beyond this |ρ|, where ``A`` is numerically singular.
_RHO_EDGE = 0.995


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``data``."""

    lu_solve: Callable
    nonnegative: bool  # every ρ at least 0
    alpha_fixed: bool
    store_eta: bool


def _krylov_basis(solve, X, W_k, degree):
    """``V_0 = A⁻¹X``, ``V_{j+1} = A⁻¹W_kV_j``, so ``(A − δW_k)⁻¹X = Σ_j δʲV_j``."""
    V = [solve(X)]
    for _ in range(degree):
        V.append(solve(W_k @ V[-1]))
    return jnp.stack(V)


def _eval_basis(V, step):
    """``Σ_j stepʲ V_j`` by Horner's rule."""
    U = V[-1]
    for j in range(V.shape[0] - 2, -1, -1):
        U = V[j] + step * U
    return U


def _series_radius(V):
    """The ``|step|`` within which :func:`_eval_basis` is accurate, by the root test.

    The JAX form of :func:`..count_panel._filters._series_radius`.  Near the
    edge of stability the radius falls far below any fixed step.
    """
    norms = jnp.maximum(jnp.sqrt(jnp.sum(V * V, axis=(1, 2))), 1e-300)
    j = jnp.arange(1, V.shape[0], dtype=jnp.float64)
    return _RADIUS_SAFETY * jnp.min((norms[0] / norms[1:]) ** (1.0 / j))


def _rho_log_density(rho, U, z, omega, P0, mu0):
    """``log p(ρ | ω, z)`` with β integrated out, given the filtered design ``U``.

    ``−½ log|M| − ½(r'Ωr − v'M⁻¹v)`` with ``M = P₀ + U'ΩU``, ``r = z − Uμ₀`` and
    ``v = U'Ωr``.  ``log|A|`` cancels when β is integrated out.
    """
    M = U.T @ (omega[:, None] * U) + P0 + 1e-10 * jnp.eye(U.shape[1])
    L = jnp.linalg.cholesky(M)
    r = z - U @ mu0
    q = solve_triangular(L, U.T @ (omega * r), lower=True)
    density = -jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * (r @ (omega * r) - q @ q)
    return jnp.where(jnp.abs(rho) > _RHO_EDGE, -jnp.inf, density)


# ---------------------------------------------------------------------------
# The steps.  ``st["rho"]`` is ``(ρ_d, ρ_o, ρ_w)``, and ``d`` the data.
# ---------------------------------------------------------------------------


def _omega_step(spec, d, st, key):
    """The Pólya–Gamma weights at the current log means."""
    solve = bind_sar_solve(spec.lu_solve, d["sar"])
    alpha = st["alpha"]
    eta = solve(st["rho"], d["X"] @ st["beta"]) + d["off"]
    psi = jnp.clip(eta - jnp.log(alpha), -20.0, 20.0)
    omega = make_pg_draw()(jnp.maximum(d["y"] + alpha, 1e-3), psi, key)
    return st | {"omega": omega}


def _rho_step(spec, d, st, k, key, tuning):
    """Direction ``k``'s ρ, β integrated out, by a slice.

    Candidates inside the series' radius are evaluated from the basis; those
    outside it take a direct solve, as in the NumPy sampler.  Rejecting them
    instead would confine each slice to a window around the basis center, a
    state-dependent truncation that does not leave the conditional invariant.
    The basis is built at the current ρ every time: it depends on all three.
    """
    solve = bind_sar_solve(spec.lu_solve, d["sar"])
    X, rho, omega, alpha = d["X"], st["rho"], st["omega"], st["alpha"]
    V = _krylov_basis(lambda rhs: solve(rho, rhs), X, d["lags"][k], SERIES_DEGREE)
    radius = jnp.minimum(SERIES_MAX_STEP, _series_radius(V))
    z = 0.5 * (d["y"] - alpha) / omega + jnp.log(alpha) - d["off"]

    def direct(r):
        return solve(rho.at[k].set(jnp.clip(r, -_RHO_EDGE, _RHO_EDGE)), X)

    def log_density(r):
        step = r - rho[k]
        U = jax.lax.cond(
            jnp.abs(step) <= radius, lambda: _eval_basis(V, step), lambda: direct(r)
        )
        return _rho_log_density(r, U, z, omega, d["P0"], d["mu0"])

    # The joint stability wall |ρ_d| + |ρ_o| + |ρ_w| < ρ_upper.
    room = d["rho_hi"] - jnp.sum(jnp.abs(rho.at[k].set(0.0)))
    lower = 0.0 if spec.nonnegative else -jnp.inf
    draw, _, left, right = jax_slice_sample_1d(
        log_density,
        rho[k],
        jnp.maximum(jnp.maximum(d["rho_lo"], -room), lower),
        jnp.minimum(d["rho_hi"], room),
        key=key,
        w=st["widths"][k],
        return_steps=True,
    )
    width = adapt_slice_width(st["widths"][k], left, right, tuning)
    return st | {
        "rho": rho.at[k].set(draw),
        "widths": st["widths"].at[k].set(width),
    }


def _beta_step(spec, d, st, key):
    """``β | ρ, ω, α``, and the log means it gives."""
    omega, alpha = st["omega"], st["alpha"]
    U = bind_sar_solve(spec.lu_solve, d["sar"])(st["rho"], d["X"])
    P = (U * omega[:, None]).T @ U + d["P0"] + 1e-10 * jnp.eye(U.shape[1])
    weighted = 0.5 * (d["y"] - alpha) + omega * (jnp.log(alpha) - d["off"])
    beta = gaussian_draw(P, U.T @ weighted + d["P0"] @ d["mu0"], key)
    return st | {"beta": beta}, U @ beta + d["off"]


def _alpha_step(d, st, eta, key):
    """``α`` given the log means, on the NB likelihood."""
    y, mu, y_eta = d["y"], jnp.exp(eta), d["y"] @ eta

    def loglik(log_a):
        a = jnp.exp(log_a)
        cells = jnp.sum(gammaln(y + a) - (y + a) * jnp.log(mu + a))
        return cells + y_eta + y.size * (a * log_a - gammaln(a))

    alpha = dispersion_draw(
        loglik, st["alpha"], d["alpha_sigma"], d["alpha_nu"], key, w=1.0
    )
    return st | {"alpha": alpha}


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, data) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        key, k_omega = jax.random.split(key)
        key, k_d, k_o, k_w, k_beta = jax.random.split(key, 5)
        _, k_alpha = jax.random.split(key)
        st = _omega_step(spec, d, st, k_omega)
        for k, k_rho in enumerate((k_d, k_o, k_w)):
            st = _rho_step(spec, d, st, k, k_rho, tuning)
        st, eta = _beta_step(spec, d, st, k_beta)
        if not spec.alpha_fixed:
            st = _alpha_step(d, st, eta, k_alpha)
        rho_d, rho_o, rho_w = st["rho"]
        draws = {
            "rho_d": rho_d,
            "rho_o": rho_o,
            "rho_w": rho_w,
            "beta": st["beta"],
            "alpha": st["alpha"],
        }
        if spec.store_eta:
            draws["eta"] = eta
        return st, draws

    return sweep


def run_chains_jax_flow(
    y,
    X,
    filt,
    priors,
    seeds,
    draws,
    tune,
    *,
    offset=None,
    store_log_lik=False,
    progressbar=False,
):
    """Run the unrestricted flow NB Gibbs sampler on the JAX backend.

    ``filt`` is the :class:`~..count_panel._filters.FlowUnrestrictedFilter` of one
    period.  ``offset`` adds to the log means after the filter.  Returns one dict
    per seed with keys ``rho_d``, ``rho_o``, ``rho_w``, ``beta``, ``alpha`` and,
    with ``store_log_lik``, ``log_lik``.
    """
    ensure_x64()
    # Each chain's factors at the several ρ of a sweep stay live in the cache.
    set_sparsax_lu_cache_size(max(32, 8 * len(seeds)))
    lags = [W.tocsr() for W in filt.lags.values()]
    lu_solve, sar = sar_lu(*lags)
    y, k = np.asarray(y, dtype=np.float64), X.shape[1]
    mu0, P0, _ = beta_prior_precision(priors.beta_mu, None, priors.beta_cov, k)
    lower, upper = priors.rho_bounds
    data = {
        "y": jnp.asarray(y),
        "X": jnp.asarray(X, dtype=jnp.float64),
        "off": jnp.asarray(
            np.zeros(y.size) if offset is None else offset, dtype=jnp.float64
        ),
        "sar": sar,
        "lags": [jsparse.BCOO.from_scipy_sparse(W) for W in lags],
        "mu0": jnp.asarray(mu0),
        "P0": jnp.asarray(P0),
        "rho_lo": jnp.float64(lower),
        "rho_hi": jnp.float64(upper),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "alpha_nu": jnp.float64(priors.alpha_nu),
    }
    spec = Spec(
        lu_solve=lu_solve,
        nonnegative=filt.positive,
        alpha_fixed=priors.alpha_fixed is not None,
        store_eta=bool(store_log_lik),
    )

    def start(seed):
        rng = np.random.default_rng(seed)
        beta = rng.normal(0.0, 0.1, size=k)
        return {
            "beta": jnp.asarray(beta),
            "rho": jnp.asarray(list(filt.init(rng).values())),
            "alpha": jnp.float64(priors.alpha_start),
            "omega": jnp.ones(y.size),
            "widths": jnp.full(3, 0.4),
        }

    _, traces = run_chains_chunked(
        cached_sweep(("nb_flow", spec), lambda: _make_sweep(spec)),
        [start(seed) for seed in seeds],
        seeds,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="nb_flow",
        consts=data,
    )
    if store_log_lik:
        for trace in traces:
            eta = np.clip(trace.pop("eta"), -30.0, 30.0)
            trace["log_lik"] = _nb_loglik_pointwise(y, eta, trace["alpha"][:, None])
    return traces
