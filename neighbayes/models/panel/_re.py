r"""The random-effects design of the Gaussian process classes.

Each static panel takes a normal effect per unit beside the pooled data.  With
:math:`Z_t` the covariates (and their spatial lags in the SLX, SDM and SDEM),

.. math::
    y_t = \rho W y_t + Z_t\beta + \alpha + \varepsilon_t
    \qquad \text{or} \qquad
    y_t = Z_t\beta + \alpha + u_t, \quad u_t = \lambda W u_t + \varepsilon_t,

with :math:`\varepsilon_t \sim N(0, \sigma^2 I)` and, by ``unit_effects``,

``"random"``
    :math:`\alpha \sim N(0, \sigma_\alpha^2 I)`.
``"spatial"``
    :math:`\alpha = \lambda_\alpha W \alpha + v`,
    :math:`v \sim N(0, \sigma_\alpha^2 I)`.
``"double"``
    ``"spatial"`` with ``mundlak="durbin"``: doubly correlated random effects,
    correlated with the covariates through their unit means and the means'
    spatial lag, and with each other through the SAR on what the means leave.

``mundlak`` adds those means to the design (Mundlak 1978; Debarsy 2012).

Priors
------
:math:`\sigma_\alpha` has a half-t prior (half-Cauchy by default) scaled to
``sd(y)``, :math:`\sigma^2` the package's ``Inv-Gamma(2, Var(y))``, and
:math:`\lambda_\alpha` a uniform one on the interval of the outcome's spatial
parameter.  NUTS and Gibbs share them (:meth:`RandomEffectsMixin._random_block`).

The Gibbs sampler (:mod:`neighbayes.samplers.panel`) fits every kind of effect.
NUTS fits the independent ones, and with them Student-t errors.  It samples them
non-centered by default, :math:`\alpha_i = \sigma_\alpha z_i` with
:math:`z_i \sim N(0, 1)`: the same posterior as the centered form, without the
funnel between :math:`\sigma_\alpha` and :math:`\alpha` that makes NUTS diverge
when the effects are weakly identified.  ``centered=True`` restores the centered
form, which mixes better when every unit has many observations.

Observations are stacked by period, then unit, so observation ``i`` belongs to
unit ``i % N``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..._backends.sampler_helpers import use_jax_likelihood
from ..._lazy_deps import pm, pt, pts, xr
from ...samplers._registry import register
from ...samplers._utils._beta_prior import append_independent
from .._base._shared import (
    _pointwise_gaussian_loglik,
    _write_log_likelihood_to_idata,
    beta_prior_rv,
    carries_level,
    within_group_variance,
)
from .._mixins._count_panel import effects_design, period_dummies
from ..priors import REGibbsPriors

#: The outcome's process, by the name of its spatial parameter.
_PROCESS = {None: None, "rho": "lag", "lam": "error"}


class RandomEffectsMixin:
    """The random-effects design of every Gaussian process class (see the module).

    ``GaussianDesigns`` sets ``_unit_effects``, ``_mundlak`` and
    ``_period_effects`` before the base class builds the pooled data, and calls
    :meth:`_init_random` after.
    """

    #: ``"random"`` or ``"spatial"``, the effects' own distribution.
    _unit_effects: str | None = None
    _mundlak: bool | str = False
    _period_effects: bool = False

    def _init_random(self) -> None:
        """Add the unit means to the design, and absorb what period effects do."""
        self._validate_wx_columns()
        self._unit_idx = np.arange(self._N * self._T) % self._N
        self._X, self._feature_names, keep, self._mundlak_names, absorbed = (
            effects_design(
                self._X,
                self._feature_names,
                self._N,
                self._T,
                3 if self._period_effects else 1,
                self._mundlak,
                W=self._W_sparse,
                lagged=self._wx_column_indices if self._has_wx_in_beta else (),
            )
        )
        if keep is not None:
            self._keep_columns(keep)
        if absorbed:
            warnings.warn(
                f"{absorbed} vary only over time and are absorbed by the time "
                "effects; their coefficients are not identified.",
                UserWarning,
                stacklevel=5,
            )
        self._D_tau = None
        if self._period_effects:
            if not carries_level(self._X):
                raise ValueError(
                    "Time effects are shifts from the first period, and random "
                    "unit effects have mean zero, so the design must carry the "
                    "level: keep the formula's intercept."
                )
            self._D_tau = period_dummies(self._N, self._T, 1)

    def _keep_columns(self, keep) -> None:
        """Point the lagged columns at the covariates left, and drop the others' lags."""
        position = {int(j): i for i, j in enumerate(keep)}
        kept = [c for c, j in enumerate(self._wx_column_indices) if j in position]
        self._wx_column_indices = [position[self._wx_column_indices[c]] for c in kept]
        self._wx_feature_names = [self._wx_feature_names[c] for c in kept]
        self._WX = self._WX[:, kept]
        self._validate_wx_columns()

    @property
    def _jacobian_shift(self) -> float:
        """``T`` under period effects inside a lag of a row-standardized ``W``.

        Their dummies are parameters, so an error process needs no such term: its
        filter reaches them, and integrating them out supplies it.
        """
        if self._design != "random":
            return super()._jacobian_shift
        if not self._period_effects or self._jacobian_param != "rho":
            return 0.0
        return float(self._T) if self._W_row_standardized() else 0.0

    @property
    def _period_labels(self) -> list[str]:
        return [f"t{t}" for t in range(1, self._T)]

    def _model_coords_random(self, extra=None) -> dict:
        coords = super()._model_coords(extra)
        coords["unit"] = list(range(self._N))
        if self._period_effects:
            coords["time"] = self._period_labels
        return coords

    def _random_block(self) -> tuple[np.ndarray, REGibbsPriors]:
        """``(Z, priors)``: the covariates and any period dummies, with their priors.

        The covariates keep the package's data-scaled default of Gelman et al.
        (2008), and each period's effect is ``N(time_effect_mu,
        time_effect_sigma²)``, by default ``N(0, (2.5 sd(y))²)``.
        """
        Z, p = self._design_matrix(), self.priors
        mu, cov = self._resolved_beta_cov(Z, self._design_names())
        sd_y = float(np.std(self._y))
        if self._period_effects:
            m = self._D_tau.shape[1]
            sigma = float(p.get("time_effect_sigma", 2.5 * sd_y))
            mu = np.r_[mu, np.full(m, float(p.get("time_effect_mu", 0.0)))]
            cov = append_independent(cov, np.full(m, sigma))
            Z = np.hstack([Z, self._D_tau])
        bounds = self._logdet_bounds
        return Z, REGibbsPriors(
            beta_mu=mu,
            beta_sigma=np.sqrt(np.diag(cov)),
            beta_cov=cov,
            sigma2_alpha=float(p.get("sigma2_alpha", 2.0)),
            sigma2_beta=float(
                p.get("sigma2_beta", within_group_variance(self._y, self._unit_idx))
            ),
            unit_effect_sd_nu=float(p.get("unit_effect_sd_nu", 1.0)),
            unit_effect_sd_scale=float(p.get("unit_effect_sd_scale", sd_y)),
            rho_lower=float(bounds.rho_min),
            rho_upper=float(bounds.rho_max),
        )

    def _random_spec(self):
        """``(spec, Z, priors)``: the model as :mod:`neighbayes.samplers.panel` reads it."""
        from ...samplers.panel._model import Spec

        Z, priors = self._random_block()
        spec = Spec(
            T=self._T,
            N=self._N,
            k=Z.shape[1],
            process=_PROCESS[self._jacobian_param],
            spatial=self._unit_effects == "spatial",
            sd_nu=priors.unit_effect_sd_nu,
            shift=self._jacobian_shift,
        )
        return spec, Z, priors

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _fit_gibbs_random(self, *, log_likelihood=False, **run) -> xr.DataTree:
        """Sample the posterior by :class:`~neighbayes.samplers.panel.REGibbs`."""
        from ...samplers.panel import REGibbs

        spec, Z, priors = self._random_spec()
        logdet = probes = None
        if spec.process or spec.spatial:
            probes = self._warmup_probes()
            logdet = self._logdet if probes is None else None
        self._fitted_probes = probes
        self._idata = REGibbs(
            spec,
            self._y,
            Z,
            self._W_sparse,
            priors,
            feature_names=self._beta_names(),
            logdet=logdet,
            probes=probes,
            period_labels=self._period_labels if self._period_effects else (),
        ).fit(**run)
        if log_likelihood:
            self._reconstruct_panel_log_likelihood()
        return self._idata

    def _build_pymc_model_random(self, nuts_sampler: str = "pymc") -> pm.Model:
        """The PyMC model under independent effects.

        The JAX samplers need an observed variable, so for them the error
        process's likelihood is a :class:`pymc.CustomDist`, which also captures
        its pointwise values; otherwise it is a :func:`pymc.Potential`.
        """
        if self._unit_effects == "spatial":
            raise NotImplementedError(
                "Spatial unit effects are fitted by Gibbs sampling: use "
                "sampler='gibbs' (the default)."
            )
        Z, pv = self._random_block()
        k = Z.shape[1] - (self._T - 1 if self._period_effects else 0)
        name = self._jacobian_param
        with pm.Model(coords=self._model_coords()) as model:
            if name is not None:
                par = pm.Uniform(name, lower=pv.rho_lower, upper=pv.rho_upper)
            beta = beta_prior_rv(
                "beta", pv.beta_mu[:k], pv.beta_cov[:k, :k], dims="coefficient"
            )
            mean = pt.dot(Z[:, :k], beta)
            if self._period_effects:
                tau = pm.Normal(
                    "time_effect", pv.beta_mu[k:], pv.beta_sigma[k:], dims="time"
                )
                mean = mean + pt.dot(Z[:, k:], tau)
            sigma2 = pm.InverseGamma(
                "sigma2", alpha=pv.sigma2_alpha, beta=pv.sigma2_beta
            )
            sigma = pm.Deterministic("sigma", pt.sqrt(sigma2))
            mean = mean + self._pymc_effects(pv)[self._unit_idx]

            def innovation(sd):
                if self.robust:
                    return pm.StudentT.dist(nu=self._nu, mu=0.0, sigma=sd)
                return pm.Normal.dist(mu=0.0, sigma=sd)

            if name == "lam":
                self._observe_filtered(par, mean, sigma, innovation, nuts_sampler)
                return model
            if name == "rho":
                mean = mean + par * self._Wy
                pm.Potential("jacobian", self._symbolic_jacobian(par))
            if self.robust:
                pm.StudentT("obs", nu=self._nu, mu=mean, sigma=sigma, observed=self._y)
            else:
                pm.Normal("obs", mu=mean, sigma=sigma, observed=self._y)
        return model

    def _pymc_effects(self, pv: REGibbsPriors):
        """``unit_effect`` and its sd, centered or not, inside a model context."""
        nu, scale = pv.unit_effect_sd_nu, pv.unit_effect_sd_scale
        if nu == 1.0:
            sd = pm.HalfCauchy("unit_effect_sd", beta=scale)
        else:
            sd = pm.HalfStudentT("unit_effect_sd", nu=nu, sigma=scale)
        if self.centered:
            return pm.Normal("unit_effect", mu=0.0, sigma=sd, dims="unit")
        raw = pm.Normal("unit_effect_raw", mu=0.0, sigma=1.0, dims="unit")
        return pm.Deterministic("unit_effect", sd * raw, dims="unit")

    def _observe_filtered(self, lam, mean, sigma, innovation, nuts_sampler) -> None:
        """The error process's likelihood, ``(I - lam W)(y - mean)`` and its Jacobian."""
        W, jacobian = self._W_pt_sparse, self._symbolic_jacobian

        def filtered(y, lam, mean):
            r = y - mean
            return r - lam * pts.structured_dot(W, r[:, None]).flatten()

        if not use_jax_likelihood(nuts_sampler):
            eps = filtered(self._y, lam, mean)
            pm.Potential("eps_loglik", pm.logp(innovation(sigma), eps).sum())
            pm.Potential("jacobian", jacobian(lam))
            return
        # The Jacobian counts T periods already; spread it over the observations.
        share = 1.0 / self._y.size

        def logp(value, lam, mean, sigma):
            eps = filtered(value, lam, mean)
            return pm.logp(innovation(sigma), eps) + jacobian(lam) * share

        pm.CustomDist("obs", lam, mean, sigma, logp=logp, observed=self._y)

    # ------------------------------------------------------------------
    # From the posterior
    # ------------------------------------------------------------------

    def _fitted_mean_from_posterior_random(self) -> np.ndarray:
        """Fitted values at the posterior means, the effects included."""
        fitted = self._design_matrix() @ self._posterior_mean("beta")
        fitted = fitted + self._posterior_mean("unit_effect")[self._unit_idx]
        if self._period_effects:
            fitted = fitted + self._D_tau @ self._posterior_mean("time_effect")
        if self._jacobian_param == "rho":
            fitted = fitted + float(self._posterior_mean("rho")) * self._Wy
        return fitted

    def _reconstruct_panel_log_likelihood_random(self, **_) -> None:
        """Each observation's share of ``log p(y | theta, effects)``, per draw.

        ``fit`` turns it into the leave-one-out conditional
        (``_store_conditional_log_likelihood``) and keeps its sum.
        """
        post, name = self._idata.posterior, self._jacobian_param
        sigma = post["sigma"].values.reshape(-1)
        par = post[name].values.reshape(-1) if name else np.zeros_like(sigma)
        e = self._static_innovations(post, name, par, unit_effects=True)
        nu = np.full(sigma.size, self._nu) if self.robust else None
        ll = _pointwise_gaussian_loglik(e, sigma, nu)
        if name:
            jacobian = self._T * self._fitted_logdet.values(par)
            jacobian = jacobian - self._jacobian_shift * np.log1p(-par)
            ll = ll + jacobian[:, None] / e.shape[1]
        shape = (post.sizes["chain"], post.sizes["draw"], -1)
        _write_log_likelihood_to_idata(self._idata, ll.reshape(shape))


register("gaussian", "panel_re", backends={"numpy", "jax"})
