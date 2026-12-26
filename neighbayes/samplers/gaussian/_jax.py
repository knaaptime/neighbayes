r"""JAX backend of the Gaussian SAR, SEM, SDM and SDEM sampler (:mod:`._core`).

The same partially collapsed sweep, with the same conditionals:

- the mixing variances of Student-t errors, for a robust model;
- :math:`\sigma^2 \mid \beta, \rho`, an inverse gamma;
- :math:`\rho \mid \sigma^2` by slice sampling, with :math:`\beta` integrated out;
- :math:`\beta \mid \rho, \sigma^2`, a Normal, straight after the draw that
  integrated it out, so that each kept triple is a joint draw.

With :math:`y^*` and :math:`X^*` the filtered data, :math:`P = X^{*\top}X^*/\sigma^2
+ P_0 = LL^\top` and :math:`h = X^{*\top}y^*/\sigma^2 + P_0\mu_0`,

.. math::

    \log p(\rho \mid \sigma^2, y) = \log|I - \rho W|
    - \frac{y^{*\top} y^*}{2\sigma^2} - \log|L| + \tfrac12 \lVert L^{-1}h \rVert^2
    + \text{const}.

A lag filters :math:`y` only, so :math:`L` is fixed within a sweep; an error
filters :math:`X` too, and each evaluation factors a :math:`k \times k` matrix.
Neither reads anything of length :math:`n`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln

from ..._jax_dispatch import ensure_x64
from ..._logdet import jax_evaluator
from .._utils._beta_prior import priors_precision
from .._utils._jax_slice import adapt_slice_width, jax_slice_sample_1d
from .._utils._jax_utils import (
    MidpointUpdate,
    WarmupMidpoint,
    cached_sweep,
    run_chains_chunked,
)


@dataclass(frozen=True)
class Spec:
    """What the compiled sweep fixes; every array comes to it in ``consts``."""

    #: Spatial errors (SEM, SDEM) rather than a spatial lag.
    error: bool
    #: The log-determinant's form and the periods it counts
    #: (:func:`neighbayes._logdet.jax_evaluator`).
    logdet_kind: str
    T: int = 1
    #: ``m`` in the ``-m log(1 - rho)`` of a panel's period effects.
    jacobian_shift: float = 0.0
    #: Student-t degrees of freedom; ``None`` for Gaussian errors.
    nu: float | None = None
    log_lik: bool = False

    @property
    def parameter(self) -> str:
        return "lam" if self.error else "rho"


def _moments(c, w=None):
    """The cross-products the density of ρ reads, each row weighted by ``w``."""

    def weigh(a):
        return a if w is None else (a.T * w).T

    y, Wy, X = c["y"], c["Wy"], c["X"]
    yw, Xw = weigh(y), weigh(X)
    m = {
        "yy": yw @ y,
        "yWy": yw @ Wy,
        "WyWy": weigh(Wy) @ Wy,
        "XX": Xw.T @ X,
        "Xy": Xw.T @ y,
        "XWy": Xw.T @ Wy,
    }
    if "WX" in c:
        WX = c["WX"]
        WXw = weigh(WX)
        XWX = Xw.T @ WX
        m["XWX"] = XWX + XWX.T
        m["WXWX"] = WXw.T @ WX
        m["WXy"] = WXw.T @ y
        m["WXWy"] = WXw.T @ Wy
    return m


def _filtered(spec, c, m, sigma2):
    """``at(ρ) -> (L, L⁻¹h, y*'y*)``: what ρ's density and β's draw need at ρ."""

    def ss(rho):
        return m["yy"] - 2.0 * rho * m["yWy"] + rho * rho * m["WyWy"]

    if spec.error:

        def at(rho):
            XX = m["XX"] - rho * m["XWX"] + rho * rho * m["WXWX"]
            Xy = m["Xy"] - rho * (m["XWy"] + m["WXy"]) + rho * rho * m["WXWy"]
            L = jnp.linalg.cholesky(XX / sigma2 + c["P0"])
            return L, solve_triangular(L, Xy / sigma2 + c["P0mu"], lower=True), ss(rho)

    else:
        L = jnp.linalg.cholesky(m["XX"] / sigma2 + c["P0"])
        h = jnp.stack([m["Xy"] / sigma2 + c["P0mu"], m["XWy"] / sigma2], axis=1)
        z = solve_triangular(L, h, lower=True)

        def at(rho):
            return L, z[:, 0] - rho * z[:, 1], ss(rho)

    return at


def _residual(spec, c, beta, rho):
    X = c["X"] - rho * c["WX"] if spec.error else c["X"]
    return c["y"] - rho * c["Wy"] - X @ beta


def _error_log_density(eps, sigma2, nu):
    """Pointwise Normal(0, σ²) or, with ``nu``, Student-t log density."""
    if nu is None:
        return -0.5 * (eps * eps / sigma2 + jnp.log(2.0 * jnp.pi * sigma2))
    return (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * jnp.log(nu * jnp.pi * sigma2)
        - 0.5 * (nu + 1.0) * jnp.log1p(eps * eps / (nu * sigma2))
    )


def _make_sweep(spec):
    logdet = jax_evaluator(spec.logdet_kind, spec.T)

    def jacobian(rho, c):
        value = logdet(rho, c["logdet"])
        if spec.jacobian_shift:
            value = value - spec.jacobian_shift * jnp.log1p(-rho)
        return value

    def sweep(st, key, tuning, c):
        k_beta, k_sigma2, k_rho, k_v = jax.random.split(key, 4)
        eps = _residual(spec, c, st["beta"], st["rho"])
        if spec.nu is None:
            m, ss = c["moments"], eps @ eps
        else:
            # vᵢ | · ~ InvGamma((ν + 1)/2, (ν + εᵢ²/σ²)/2); the weights are 1/vᵢ.
            g = jax.random.gamma(k_v, 0.5 * (spec.nu + 1.0), eps.shape)
            w = 2.0 * g / (spec.nu + eps * eps / st["sigma2"])
            m, ss = _moments(c, w), w @ (eps * eps)
        sigma2 = (c["b0"] + 0.5 * ss) / jax.random.gamma(k_sigma2, c["a"])

        at = _filtered(spec, c, m, sigma2)

        def log_density(rho):
            L, z, ss = at(rho)
            half_logdet_P = jnp.sum(jnp.log(jnp.diag(L))) if spec.error else 0.0
            return jacobian(rho, c) - 0.5 * ss / sigma2 - half_logdet_P + 0.5 * z @ z

        rho, _, left, right = jax_slice_sample_1d(
            log_density,
            st["rho"],
            c["rho_lo"],
            c["rho_hi"],
            key=k_rho,
            w=st["width"],
            return_steps=True,
        )
        L, z, _ = at(rho)
        noise = jax.random.normal(k_beta, z.shape)
        beta = solve_triangular(L.T, z + noise, lower=False)

        draws = {spec.parameter: rho, "beta": beta, "sigma": jnp.sqrt(sigma2)}
        if spec.log_lik:
            ll = _error_log_density(_residual(spec, c, beta, rho), sigma2, spec.nu)
            draws["log_lik"] = ll + jacobian(rho, c) / ll.size
        width = adapt_slice_width(st["width"], left, right, tuning)
        return {"beta": beta, "sigma2": sigma2, "rho": rho, "width": width}, draws

    return sweep


def _midpoint(spec, adapter) -> WarmupMidpoint:
    """Refit the log-determinant where the chains settled, and confine ρ to it."""

    def adapt(rho, *, draws, chains):
        settled = rho[:, rho.shape[1] // 2 :]
        fit = adapter.adapt(settled, draws=draws, chains=chains)
        if fit is None:
            return None
        lo, hi = jnp.float64(fit.rho_min), jnp.float64(fit.rho_max)
        # A chain may sit outside the interval its earlier draws defined.
        last = [jnp.clip(jnp.float64(r), lo, hi) for r in rho[:, -1]]
        return MidpointUpdate(
            state=(lambda st: st["rho"], last),
            consts=(
                lambda c: (c["logdet"], c["rho_lo"], c["rho_hi"]),
                (fit.jax_params(adapter.capacity), lo, hi),
            ),
        )

    return WarmupMidpoint(keep=lambda trace: trace[spec.parameter], adapt=adapt)


def run_gaussian_jax(
    y,
    X,
    W,
    priors,
    logdet,
    init,
    *,
    error,
    seeds,
    draws,
    tune,
    thin=1,
    nu=None,
    n_eff=None,
    jacobian_shift=0.0,
    slice_width=None,
    adapter=None,
    log_likelihood=False,
    progressbar=True,
    model_type="sar",
) -> list[dict]:
    """Each chain's draws of ``rho`` or ``lam``, ``beta``, ``sigma`` and any ``log_lik``.

    Parameters
    ----------
    y, X, W : ndarray of shape (n,), ndarray of shape (n, k), sparse matrix
        The data.
    priors : GaussianGibbsPriors
        Prior hyperparameters.
    logdet : Logdet
        ``log|I - ρW|`` as warmup starts on it.
    init : GaussianGibbsState
        The state every chain starts from.
    error : bool
        Spatial errors rather than a spatial lag.
    seeds : list of int
        One per chain.
    n_eff : int, optional
        The independent observations σ² counts, by default every row.
    slice_width : float, optional
        The width ρ's slice starts warmup on, by default a tenth of its range.
    adapter : WarmupJacobian or WarmupProbes, optional
        Refits ``logdet`` halfway through warmup.
    """
    ensure_x64()
    n, k = X.shape
    _, P0, P0mu = priors_precision(priors, k)
    lo, hi = priors.rho_lower, priors.rho_upper

    def f64(a):
        return jnp.asarray(a, dtype=jnp.float64)

    consts = {
        "y": f64(y),
        "X": f64(X),
        "Wy": f64(W @ y),
        "P0": f64(P0),
        "P0mu": f64(P0mu),
        "a": f64(priors.sigma2_alpha + 0.5 * (n if n_eff is None else n_eff)),
        "b0": f64(priors.sigma2_beta),
        "rho_lo": f64(lo),
        "rho_hi": f64(hi),
        "logdet": logdet.jax_params(None if adapter is None else adapter.capacity),
    }
    if error:
        consts["WX"] = f64(W @ X)
    if nu is None:
        consts["moments"] = _moments(consts)
    spec = Spec(
        error=error,
        logdet_kind=logdet.kind,
        T=logdet.T,
        jacobian_shift=float(jacobian_shift),
        nu=nu,
        log_lik=log_likelihood,
    )
    start = {
        "beta": f64(init.beta),
        "sigma2": f64(init.sigma2),
        "rho": f64(init.rho),
        "width": f64(0.1 * (hi - lo) if slice_width is None else slice_width),
    }
    _, traces = run_chains_chunked(
        cached_sweep(("gaussian", spec), lambda: _make_sweep(spec)),
        [start] * len(seeds),
        seeds,
        draws=draws,
        tune=tune,
        thin=thin,
        consts=consts,
        on_warmup_midpoint=None if adapter is None else _midpoint(spec, adapter),
        progressbar=progressbar,
        model_type=model_type,
    )
    return traces
