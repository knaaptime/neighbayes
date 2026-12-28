"""Native log-posterior for Gibbs-fitted Gaussian spatial models.

Bridge sampling needs one thing from a model: an unnormalized log-posterior it
can evaluate at arbitrary parameter vectors, plus the transform that maps stored
(constrained) draws into the unconstrained space that function lives in.
:func:`~.bayesfactor.compile_log_posterior` obtains both from PyMC's
``compile_logp``.

That is free for a NUTS fit, which already has the graph, but a Gibbs fit has
none — so the PyMC route builds and compiles an entire PyTensor graph purely as
a density oracle, costing roughly two seconds per model before bridge sampling
starts.  Every term in that graph is already available to the Gibbs path in
closed form: the priors come from ``_gaussian_priors``, the likelihood is a
Gaussian (or Student-t) quadratic form, and the Jacobian is the same
log-determinant surrogate the sampler itself used.  This module assembles them
directly.

The output must match PyMC's *absolutely*, not up to a constant: Bayes factors
compare marginal likelihoods across different models, so every normalizing
constant survives into the comparison.  ``test_native_log_posterior.py`` pins
the two against each other draw by draw, at machine precision for the Gaussian
likelihood.

Robust (Student-t) models agree to ~6e-10 per observation instead, and the
residual is not in the algebra: it is the difference between :func:`scipy.
special.gammaln` and PyTensor's own log-gamma at the same arguments, with
scipy's being the more accurate of the two.  It shows up as a constant offset,
so it shifts a log marginal likelihood by ``n * 6e-10`` — some eight orders of
magnitude below bridge sampling's own Monte-Carlo error.

Panels follow the same rule.  Fixed effects carry ``_fe_dof_potential`` and the
time-effects Jacobian term; random effects and the coefficients beside them are
integrated out analytically, so that density matches a dense Gaussian rather than
the PyMC graph, which keeps them as parameters; a dynamic panel returns ``None`` and takes the PyMC route.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.special import expit, gammaln, log_expit

from ..samplers._utils._beta_prior import beta_prior_moments

__all__ = ["native_log_posterior"]


def _normal_logp(eps: np.ndarray, sigma2: float) -> float:
    """``sum(logpdf(eps; 0, sqrt(sigma2)))``, constants included."""
    n = eps.size
    return float(
        -0.5 * n * np.log(2.0 * np.pi)
        - 0.5 * n * np.log(sigma2)
        - 0.5 * float(eps @ eps) / sigma2
    )


def _studentt_logp(eps: np.ndarray, sigma2: float, nu: float) -> float:
    """``sum(logpdf(eps; nu, 0, sqrt(sigma2)))``, constants included."""
    n = eps.size
    sigma = np.sqrt(sigma2)
    return float(
        n
        * (
            gammaln(0.5 * (nu + 1.0))
            - gammaln(0.5 * nu)
            - 0.5 * np.log(nu * np.pi)
            - np.log(sigma)
        )
        - 0.5 * (nu + 1.0) * float(np.sum(np.log1p((eps / sigma) ** 2 / nu)))
    )


def _random_effects_log_posterior(
    model,
) -> tuple[Callable, list[str], dict, Callable]:
    """Log-posterior of a Gaussian random-effects panel.

    Bridge sampling fits a normal proposal to the posterior draws, which cannot
    work over one parameter per unit when the units outnumber the draws.  The
    effects, and then the coefficients and any period effects, enter linearly
    with normal priors, so both integrate out exactly and leave the spatial
    parameters and the two scales: the density the Gibbs sampler's own
    Metropolis step uses (:mod:`..samplers.panel._model`), with its constant.
    The integral over what remains is the same :math:`p(y)`.
    """
    from ..samplers.panel._core import Evaluation
    from ..samplers.panel._model import log_constant, panel_data

    if getattr(model, "robust", False):
        raise NotImplementedError(
            "Bridge sampling needs the unit effects integrated out, which has no "
            "closed form with Student-t errors (robust=True)."
        )

    spec, Z, priors = model._random_spec()
    data, pattern = panel_data(spec, model._y, Z, model._W_sparse, priors)
    evaluation, constant = Evaluation(spec, data, pattern), log_constant(spec, data)
    logdet = model._fitted_logdet.value if spec.process or spec.spatial else None

    lo, width = priors.rho_lower, priors.rho_upper - priors.rho_lower
    scale = {"log_sigma": "sigma2_log__", "log_sd": "unit_effect_sd_log__"}
    spatial = {"par": model._jacobian_param, "lam": "unit_effect_lam"}
    names = [scale.get(name) or f"{spatial[name]}_interval__" for name in spec.names]

    def log_posterior(theta_flat: np.ndarray) -> float:
        theta = np.asarray(theta_flat, dtype=np.float64).ravel()
        x, total = np.empty(theta.size), constant
        for j, (name, u) in enumerate(zip(spec.names, theta, strict=True)):
            if name in spatial:
                x[j] = lo + width * expit(u)
                total += float(log_expit(u) + log_expit(-u))
            else:
                x[j] = 0.5 * u if name == "log_sigma" else u
        return float(total + evaluation.at(x, logdet).log_density)

    def constrained_to_unconstrained(posterior) -> np.ndarray:
        columns = []
        for name in spec.names:
            if name in spatial:
                draws = posterior[spatial[name]].values.ravel()
                columns.append(np.log((draws - lo) / (lo + width - draws)))
            elif name == "log_sigma":
                # The Gibbs samplers store sigma alone; NUTS stores both.
                columns.append(2.0 * np.log(posterior["sigma"].values.ravel()))
            else:
                columns.append(np.log(posterior["unit_effect_sd"].values.ravel()))
        return np.column_stack(columns)

    info = {"shapes": dict.fromkeys(names, ()), "sizes": dict.fromkeys(names, 1)}
    return log_posterior, names, info, constrained_to_unconstrained


def native_log_posterior(
    model,
) -> Optional[tuple[Callable, list[str], dict, Callable]]:
    """Build the :func:`compile_log_posterior` 4-tuple without a PyMC graph.

    Parameters
    ----------
    model
        A fitted Gaussian spatial model (OLS, SLX, SAR, SDM, SEM, SDEM).

    Returns
    -------
    tuple or None
        ``(log_posterior_fn, param_names, param_info, to_unconstrained)`` with
        exactly the semantics of :func:`compile_log_posterior`, or ``None`` when
        *model* falls outside the supported family — callers should then fall
        back to the PyMC route rather than treat this as an error.
    """
    jacobian_param = getattr(model, "_jacobian_param", "__missing__")
    if jacobian_param not in (None, "rho", "lam"):
        return None
    for attr in ("_gaussian_priors", "_design_matrix", "_design_names", "_y"):
        if not hasattr(model, attr):
            return None

    design = getattr(model, "_design", "static")
    if design == "random":
        return _random_effects_log_posterior(model)
    if design != "static":
        # A dynamic panel's likelihood has a time lag this module does not write.
        return None

    y = np.asarray(model._y, dtype=np.float64)
    Z = np.asarray(model._design_matrix(), dtype=np.float64)
    priors = model._gaussian_priors(Z, model._design_names())

    beta_mu, beta_cov = beta_prior_moments(
        priors["beta_mu"], priors["beta_sigma"], priors.get("beta_cov"), Z.shape[1]
    )
    beta_L = np.linalg.cholesky(beta_cov)
    ig_alpha = float(priors["sigma2_alpha"])
    ig_beta = float(priors["sigma2_beta"])
    k = Z.shape[1]

    robust = bool(getattr(model, "robust", False))
    nu = float(model._nu) if robust else 0.0

    # Fixed effects: ``_fe_dof_potential`` and the time-effects Jacobian term,
    # both zero for a cross-section.
    surplus = y.size - int(model._n_effective)
    shift = float(getattr(model, "_jacobian_shift", 0.0))

    # --- spatial parameter, its Uniform prior, and the Jacobian potential ----
    if jacobian_param is None:
        spatial_name = None
        lo = hi = 0.0
        logdet_fn = None
        Wy = None
        WZ = None
    else:
        spatial_name = jacobian_param
        lo = float(priors[f"{jacobian_param}_lower"])
        hi = float(priors[f"{jacobian_param}_upper"])
        logdet_fn = model._jacobian_logdet.value
        Wy = np.asarray(model._Wy, dtype=np.float64)
        if jacobian_param == "lam":
            # eps = (y - λWy) - (Z - λWZ)β, matching _build_pymc_model_lam.
            cached = getattr(model, "_WZ_cache", None)
            if cached is None:
                cached = np.asarray(model._spatial_lag(Z), dtype=np.float64)
                model._WZ_cache = cached
            WZ = cached

    # PyMC's ``value_vars`` follow declaration order, and every branch of
    # ``_build_pymc_model`` declares the spatial parameter first, then beta,
    # then sigma2.  The flat layout below must agree with that ordering or the
    # bridge estimator would read the blocks transposed.
    names: list[str] = []
    shapes: dict[str, tuple] = {}
    sizes: dict[str, int] = {}
    if spatial_name is not None:
        names.append(f"{spatial_name}_interval__")
        shapes[names[-1]] = ()
        sizes[names[-1]] = 1
    names.append("beta")
    shapes["beta"] = (k,)
    sizes["beta"] = k
    names.append("sigma2_log__")
    shapes["sigma2_log__"] = ()
    sizes["sigma2_log__"] = 1

    def log_posterior(theta_flat: np.ndarray) -> float:
        theta_flat = np.asarray(theta_flat, dtype=np.float64).ravel()
        offset = 0
        total = 0.0

        if spatial_name is not None:
            u = float(theta_flat[0])
            offset = 1
            s = expit(u)
            val = lo + (hi - lo) * s
            # Uniform log-density (−log(hi−lo)) plus the interval transform's
            # log-Jacobian (log((hi−lo)·s·(1−s))); the width cancels exactly.
            total += float(log_expit(u) + log_expit(-u))
        else:
            val = 0.0

        beta = theta_flat[offset : offset + k]
        offset += k
        u_s2 = float(theta_flat[offset])
        sigma2 = np.exp(u_s2)

        # beta ~ Normal(beta_mu, beta_cov), identity transform.
        z = np.linalg.solve(beta_L, beta - beta_mu)
        total += float(
            -0.5 * k * np.log(2.0 * np.pi)
            - np.sum(np.log(np.diag(beta_L)))
            - 0.5 * float(z @ z)
        )

        # sigma2 ~ InverseGamma(alpha, beta) with a log transform.  The
        # transform's log-Jacobian is log(sigma2), which absorbs one power of
        # the -(alpha+1) exponent.
        total += float(
            ig_alpha * np.log(ig_beta)
            - gammaln(ig_alpha)
            - ig_alpha * u_s2
            - ig_beta / sigma2
        )

        # Likelihood, in the same algebraic form each PyMC branch uses.
        if jacobian_param is None:
            eps = y - Z @ beta
        elif jacobian_param == "rho":
            eps = y - (val * Wy + Z @ beta)
        else:
            eps = (y - val * Wy) - (Z - val * WZ) @ beta

        total += (
            _studentt_logp(eps, sigma2, nu) if robust else _normal_logp(eps, sigma2)
        )
        total += 0.5 * surplus * u_s2

        # pm.Potential("jacobian", logdet(·)) — the same surrogate, bounds and
        # method the sampler itself used, so the two paths cannot disagree
        # about the log-determinant.
        if logdet_fn is not None:
            total += float(logdet_fn(val))
            if shift:
                total -= shift * np.log1p(-val)

        return float(total)

    def constrained_to_unconstrained(posterior) -> np.ndarray:
        n_total = posterior.sizes["chain"] * posterior.sizes["draw"]
        blocks = []
        if spatial_name is not None:
            arr = np.asarray(posterior[spatial_name].values).reshape(n_total, -1)
            blocks.append(np.log((arr - lo) / (hi - arr)))
        blocks.append(np.asarray(posterior["beta"].values).reshape(n_total, -1))
        s2 = np.asarray(posterior["sigma2"].values).reshape(n_total, -1)
        blocks.append(np.log(s2))
        return np.hstack(blocks)

    return (
        log_posterior,
        names,
        {"shapes": shapes, "sizes": sizes},
        constrained_to_unconstrained,
    )
