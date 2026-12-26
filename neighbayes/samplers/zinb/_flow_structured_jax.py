r"""JAX port of the structured separable ZINB flow sweep.

The same sweep as :mod:`._flow_structured` — selection equation, zero
allocation, count equation on the active cells, α — compiled into one XLA
program per chunk of sweeps and run thread-per-chain through
:func:`~neighbayes.samplers._utils._jax_utils.run_chains_chunked`.  Each
equation is a :func:`~..negbin_reduced._flow_structured_fe_jax.flow_equation`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

from ..._jax_dispatch import ensure_x64
from .._utils._jax_draws import dispersion_draw
from .._utils._jax_utils import cached_sweep, make_pg_draw, run_chains_chunked
from .._utils._sparsax_lu import set_sparsax_lu_cache_size
from ..negbin_reduced import _flow_structured_fe_jax as equation
from ..negbin_reduced._flow_structured import classify_flow_design
from ._core import _zinb_loglik_pointwise


@dataclass(frozen=True)
class Spec:
    """What a compiled sweep is specialized to; the arrays it reads are ``data``."""

    sel: equation.EquationSpec
    cnt: equation.EquationSpec
    alpha_fixed: bool
    keep_group_draws: bool
    store_eta: bool

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.cnt.T, self.cnt.n, self.cnt.n


def _selection_step(spec, d, st, k_omega, k_eq, tuning):
    """The selection equation: Pólya–Gamma logit on the latent allocation."""
    eta = jnp.clip(st["sel"]["eta"], -30.0, 30.0)
    omega = make_pg_draw()(jnp.ones(d["y"].size), eta.ravel(), k_omega)
    omega = omega.reshape(spec.shape)
    response = (st["z"] - 0.5) / omega
    sel = equation.update(spec.sel, d["sel"], st["sel"], omega, response, k_eq, tuning)
    return st | {"sel": sel}


def _allocation_step(d, st, key):
    """Which zeros are the count's: ``z = 1`` for an active cell."""
    alpha = st["alpha"]
    mu = jnp.exp(jnp.clip(st["cnt"]["eta"] + d["off"], -30.0, 30.0))
    pi = jax.nn.sigmoid(st["sel"]["eta"])
    log_p0 = alpha * jnp.log(alpha / (mu + alpha))
    active_zero = pi * jnp.exp(jnp.clip(log_p0, -700.0, 0.0))
    total = active_zero + (1.0 - pi)
    p = jnp.where(total > 0, active_zero / total, 0.0)
    draw = jax.random.bernoulli(key, p).astype(jnp.float64)
    return st | {"z": jnp.where(d["y"] > 0, 1.0, draw)}


def _count_step(spec, d, st, k_omega, k_eq, k_sd, tuning):
    """The count equation on the active cells; ``Ω = 0`` on the structural zeros."""
    y, off, z, alpha = d["y"], d["off"], st["z"], st["alpha"]
    psi = jnp.clip(st["cnt"]["eta"] + off - jnp.log(alpha), -30.0, 30.0)
    h = jnp.maximum(y + alpha, 1e-3)
    omega = make_pg_draw()(h.ravel(), psi.ravel(), k_omega).reshape(spec.shape)
    safe = jnp.where(z > 0, omega, 1.0)
    response = 0.5 * (y - alpha) / safe + jnp.log(alpha) - off
    cnt = equation.update(
        spec.cnt,
        d["cnt"],
        st["cnt"],
        omega * z,
        jnp.where(z > 0, response, 0.0),
        k_eq,
        tuning,
    )
    if spec.cnt.learn_sd:

        def loglik(eta):
            return _loglik(y, st["sel"]["eta"], eta + off, alpha)

        cnt = equation.exact_sd_move(spec.cnt, d["cnt"], cnt, loglik, k_sd)
    return st | {"cnt": cnt}


def _loglik(y, eta_sel, eta_cnt, alpha):
    """The ZINB log-likelihood, up to terms in ``y`` and ``alpha`` alone."""
    log_pi, log_1m_pi = -jnp.logaddexp(0.0, -eta_sel), -jnp.logaddexp(0.0, eta_sel)
    la = jnp.log(alpha)
    log_mu_a = jnp.logaddexp(eta_cnt, la)
    log_p0 = alpha * (la - log_mu_a)
    zero = jnp.logaddexp(log_1m_pi, log_pi + log_p0)
    return jnp.sum(jnp.where(y > 0, y * (eta_cnt - log_mu_a) + log_p0, zero))


def _alpha_step(d, st, key):
    """``α`` from the active cells' NB2 likelihood."""
    y = d["y"]
    mu = jnp.exp(jnp.clip(st["cnt"]["eta"] + d["off"], -30.0, 30.0))

    def loglik(log_a):
        a = jnp.exp(log_a)
        ll = (
            gammaln(y + a)
            - gammaln(a)
            + y * jnp.log(jnp.maximum(mu / (mu + a), 1e-300))
            + a * jnp.log(jnp.maximum(a / (mu + a), 1e-300))
        )
        return jnp.sum(st["z"] * ll)

    alpha = dispersion_draw(loglik, st["alpha"], d["alpha_sigma"], d["alpha_nu"], key)
    return st | {"alpha": alpha}


def _make_sweep(spec: Spec):
    """The compiled sweep, ``(state, key, tuning, data) -> (state, draws)``."""

    def sweep(st, key, tuning, d):
        k_ps, k_s, k_z, k_pc, k_c, k_a, k_sd = jax.random.split(key, 7)
        st = _selection_step(spec, d, st, k_ps, k_s, tuning)
        st = _allocation_step(d, st, k_z)
        st = _count_step(spec, d, st, k_pc, k_c, k_sd, tuning)
        if not spec.alpha_fixed:
            st = _alpha_step(d, st, k_a)

        sel, cnt = st["sel"], st["cnt"]
        draws = {
            "rho_d_zero": sel["rho_d"],
            "rho_o_zero": sel["rho_o"],
            "beta_zero": sel["beta"],
            "rho_d": cnt["rho_d"],
            "rho_o": cnt["rho_o"],
            "beta": cnt["beta"],
            "time_effect": cnt["tau"],
            "alpha": st["alpha"],
        }
        if spec.cnt.learn_sd:
            draws["group_sd"] = cnt["s_pair"]
        if spec.cnt.has_pairs:
            effects = equation.effects_of(d["cnt"], cnt)
            if spec.keep_group_draws:
                draws["group_effect"] = effects.ravel()
            else:
                moments = equation.add_to_moments(st["moments"], effects, tuning)
                st = st | {"moments": moments}
        if spec.store_eta:
            draws |= {"eta_sel": sel["eta"], "eta_cnt": cnt["eta"] + d["off"]}
        return st, draws

    return sweep


def _spec_and_data(
    y, X, Z, W_csc, W_zero_csc, n, T, priors, *, pair_effects, period_effects,
    keep_group_draws, store_eta, offset,
) -> tuple[Spec, dict]:  # fmt: skip
    """The sweep's static settings and the arrays it reads."""
    sel, sel_data = equation.flow_equation(
        W_zero_csc,
        classify_flow_design(Z, n, T),
        priors.gamma_mu,
        priors.gamma_sigma,
        rho_bounds=priors.lam_bounds,
        beta_cov=getattr(priors, "gamma_cov", None),
    )
    cnt, cnt_data = equation.flow_equation(
        W_csc,
        classify_flow_design(X, n, T),
        priors.beta_mu,
        priors.beta_sigma,
        rho_bounds=priors.rho_bounds,
        pair_effects=pair_effects,
        period_effects=period_effects,
        beta_cov=getattr(priors, "beta_cov", None),
    )
    shape = (T, n, n)
    data = {
        "y": jnp.asarray(np.reshape(y, shape), dtype=jnp.float64),
        # Adds to the count's log mean after its filter.
        "off": jnp.asarray(
            np.zeros(shape) if offset is None else np.reshape(offset, shape),
            dtype=jnp.float64,
        ),
        "alpha_sigma": jnp.float64(priors.alpha_sigma),
        "alpha_nu": jnp.float64(priors.alpha_nu),
        "sel": sel_data,
        "cnt": cnt_data,
    }
    spec = Spec(
        sel=sel,
        cnt=cnt,
        alpha_fixed=priors.alpha_fixed is not None,
        keep_group_draws=bool(keep_group_draws),
        store_eta=bool(store_eta),
    )
    return spec, data


def _start_states(spec, d, y, X, Z, offset, alpha_fixed, seeds, slice_width) -> list:
    """Jittered starts: the count's log-linear fit, the selection's observed share."""
    shape = spec.shape
    positive = y > 0
    share = float(np.clip(positive.mean() * 1.5, 0.05, 0.95))
    rows = positive if positive.sum() > X.shape[1] else np.ones(y.size, bool)
    target = np.log(y + 0.5) - (0.0 if offset is None else np.ravel(offset))
    b0 = np.linalg.lstsq(X[rows], target[rows], rcond=None)[0]
    const = np.flatnonzero(np.all(Z == Z[:1], axis=0) & (Z[0] != 0))
    C0 = np.zeros(shape[1:])
    if spec.cnt.has_pairs:
        C0 = np.log(y.reshape(shape).mean(axis=0) + 0.5) - np.log(y.mean() + 0.5)

    def start(seed):
        rng = np.random.default_rng(int(seed))
        g0 = rng.normal(0.0, 0.1, size=Z.shape[1])
        if const.size:
            g0[const[0]] += np.log(share / (1.0 - share)) / Z[0, const[0]]
        b = b0 + rng.normal(0.0, 0.1, size=b0.size)
        rho = rng.uniform(-0.1, 0.1, size=4)
        z = np.where(positive, 1.0, rng.binomial(1, 0.5, size=y.size))
        st = {
            "sel": equation.start_state(
                spec.sel, d["sel"], g0, np.zeros(shape[1:]), *rho[:2], slice_width
            ),
            "cnt": equation.start_state(
                spec.cnt, d["cnt"], b, C0, *rho[2:], slice_width
            ),
            "alpha": jnp.float64(1.0 if alpha_fixed is None else alpha_fixed),
            "z": jnp.asarray(z.reshape(shape)),
        }
        if spec.cnt.has_pairs and not spec.keep_group_draws:
            st["moments"] = equation.no_moments(spec.cnt.n)
        return st

    return [start(seed) for seed in seeds]


def run_chains_jax_zinb_flow_structured(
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
    keep_group_draws: bool = True,
    jax_seeds,
    slice_width: float = 0.4,
    store_log_lik: bool = False,
    progressbar=False,
    offset=None,
):
    """Run the structured separable ZINB flow sampler on JAX, one dict per chain.

    ``offset`` (stacked like ``y``) adds to the count part's log mean after its
    filter.  The keys are those of
    :func:`~neighbayes.samplers.zinb._flow_structured.run_chain_zinb_flow_structured`.
    """
    ensure_x64()
    set_sparsax_lu_cache_size(max(32, 16 * len(jax_seeds)))
    y = np.asarray(y, dtype=np.float64)
    X, Z = np.asarray(X, dtype=np.float64), np.asarray(Z, dtype=np.float64)
    spec, data = _spec_and_data(
        y, X, Z, W_csc, W_zero_csc, n, T, priors, pair_effects=pair_effects,
        period_effects=period_effects, keep_group_draws=keep_group_draws,
        store_eta=store_log_lik, offset=offset,
    )  # fmt: skip
    final, traces = run_chains_chunked(
        cached_sweep(("zinb_flow", spec), lambda: _make_sweep(spec)),
        _start_states(
            spec, data, y, X, Z, offset, priors.alpha_fixed, jax_seeds, slice_width
        ),
        jax_seeds,
        tune=tune,
        draws=draws,
        progressbar=progressbar,
        model_type="zinb_flow",
        consts=data,
    )
    equation.warn_unconverged_cg(st["cnt"]["cg_resid"] for st in final)
    for st, trace in zip(final, traces):
        trace["rho_w_zero"] = -trace["rho_d_zero"] * trace["rho_o_zero"]
        trace["rho_w"] = -trace["rho_d"] * trace["rho_o"]
        if "moments" in st:
            mean, sd = equation.mean_and_sd(st["moments"])
            trace["group_effect_mean"] = mean.ravel()
            trace["group_effect_sd"] = sd.ravel()
        trace["log_lik"] = None
        if store_log_lik:
            eta_sel = trace.pop("eta_sel").reshape(draws, -1)
            eta_cnt = trace.pop("eta_cnt").reshape(draws, -1)
            trace["log_lik"] = _zinb_loglik_pointwise(
                y[None, :], eta_sel, eta_cnt, trace["alpha"][:, None]
            )
    return traces
