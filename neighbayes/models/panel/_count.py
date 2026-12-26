r"""The NB2 count panel with random unit effects and period effects.

.. math::

    \eta_t = X_t \beta + c + \tau_t \mathbf 1,
    \qquad c \sim N(\mu, \sigma^2 I),
    \qquad y_{it} \sim \mathrm{NB2}(e^{\eta_{it}}, \alpha),

stacked time-first over ``T`` periods of ``N`` units: the panel design of
:class:`~neighbayes.models.NegBin`.  (:class:`~neighbayes.models.SARNegBin`'s
panel is latent, :mod:`..cross_section._latent_negbin`.)  Its Pólya–Gamma Gibbs
sampler (:mod:`neighbayes.samplers.count_panel`) draws β, the period effects and
the unit effects jointly; ``sampler="nuts"`` runs the PyMC model instead.

``unit_effects="random"`` and ``time_effects=True`` set the effects.  The
Gaussian panels' within transform does not carry to a log link, so the effects
are parameters, held as a unit index rather than dummy columns
(:mod:`~neighbayes.models._mixins._count_panel`).  Under unit effects the
dispersion α and the period effects carry an incidental-parameter
bias of order ``1/T`` (Allison & Waterman 2002).

``priors={"alpha_fixed": a}`` holds α at ``a``; a large value (10-20 times the
typical mean count) gives an essentially Poisson model that keeps the exact
Pólya–Gamma sampler (:mod:`~neighbayes.models._base._nb`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytensor.tensor as pt

from ..._lazy_deps import pm, xr
from ...samplers._registry import register
from .._base._nb import nb_alpha_fixed, nb_alpha_rv
from .._base._shared import beta_prior_rv
from .._mixins._count_panel import CountPanelFEMixin


class _CountPanel(CountPanelFEMixin):
    """NegBin's panel design (``"panel"``)."""

    def _model_coords_panel(self, extra: Optional[dict] = None) -> dict:
        coords = super()._model_coords(extra)
        coords.update(self._fe_coords())
        return coords

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _fit_gibbs_panel(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
        store_effects: Optional[bool] = None,
        log_likelihood: bool = False,
    ) -> xr.DataTree:
        """Sample via Pólya–Gamma Gibbs (registry entry ``("count", "panel")``).

        Reached through :meth:`SpatialModel.fit` with ``sampler="gibbs"``,
        the default (``sampler="nuts"`` runs :meth:`_build_pymc_model`).  ``store_effects``
        (a ``fit`` keyword) keeps every draw of the unit effects — by default
        when they fit in about 500 MB — and otherwise their posterior mean and
        sd in ``idata["unit_effect_summary"]``.
        """
        from ...samplers.count_panel._filters import NoFilter

        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        return self._run_count_panel_gibbs(
            NoFilter(),
            beta_mu=beta_mu,
            beta_sigma=np.sqrt(np.diag(beta_cov)),
            beta_cov=beta_cov,
            alpha_sigma=float(self.priors.get("alpha_sigma", 2.5)),
            alpha_nu=float(self.priors.get("alpha_nu", 3.0)),
            alpha_fixed=nb_alpha_fixed(self.priors),
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=random_seed,
            thin=thin,
            progressbar=progressbar,
            n_jobs=n_jobs,
            log_likelihood=log_likelihood,
            store_effects=store_effects,
            model_type=type(self).__name__,
        )

    def _build_pymc_model_panel(self) -> pm.Model:
        """The same model and priors in PyMC."""
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            beta = beta_prior_rv("beta", beta_mu, beta_cov, dims="coefficient")
            inner, outer = self._pymc_fe_terms()
            eta = self._with_offset(pt.dot(X_t, beta) + inner + outer)
            alpha = nb_alpha_rv(
                nb_alpha_fixed(self.priors),
                float(self.priors.get("alpha_nu", 3.0)),
                float(self.priors.get("alpha_sigma", 2.5)),
            )
            pm.NegativeBinomial(
                "obs", mu=pt.exp(eta), alpha=alpha, observed=self._y_int_vec
            )
        return model

    # ------------------------------------------------------------------
    # Posterior summaries
    # ------------------------------------------------------------------

    def _posterior_predictive_panel(
        self,
        n_draws: Optional[int] = None,
        random_seed: Optional[int] = None,
    ) -> np.ndarray:
        """Posterior-predictive counts, shape ``(n_draws, N·T)``, time-first."""
        self._require_fit()
        post = self._idata.posterior
        beta = post["beta"].values.reshape(-1, len(self._feature_names))
        total = beta.shape[0] if n_draws is None else min(int(n_draws), beta.shape[0])
        alpha = post["alpha"].values.reshape(-1)
        rng = np.random.default_rng(random_seed)
        eta = beta[:total] @ self._X.T
        for effect in self._fe_draws(total):
            if effect is not None:
                eta = eta + effect
        eta = self._with_offset(eta)
        return np.stack(
            [self._count_draw(rng, eta[g], float(alpha[g])) for g in range(total)]
        )

    def _fitted_mean_from_posterior_panel(self) -> np.ndarray:
        """Expected counts ``exp(η)`` at the posterior means."""
        self._require_fit()
        post = self._idata.posterior
        eta = self._X @ self._posterior_mean("beta")
        if self._fe_groups:
            if self._effect_name() in post.data_vars:
                c = self._posterior_mean(self._effect_name())
            else:
                c = self._idata[self._effect_name("_summary")]["mean"].values
            eta = eta + np.asarray(c)[self._row_group]
        if self._fe_periods:
            eta = eta + self._D_tau @ self._posterior_mean("time_effect")
        return np.exp(self._with_offset(eta))

    def _compute_impacts_posterior_panel(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Impacts on the log-mean scale for each draw: direct only."""
        return self._sem_effects()


def _run_count_panel(
    model,
    *,
    draws,
    tune,
    chains,
    random_seed,
    thin,
    n_jobs,
    progressbar,
    backend,
    store_effects=None,
    log_likelihood=False,
):
    """Registry runner for the NB count panels: a thin adapter over ``_fit_gibbs``.

    NumPy-only, so ``backend`` is always ``"numpy"``.
    """
    return model._fit_gibbs(
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=random_seed,
        thin=thin,
        n_jobs=n_jobs,
        progressbar=progressbar,
        store_effects=store_effects,
        log_likelihood=log_likelihood,
    )


register(
    "count",
    "panel",
    run=_run_count_panel,
    backends={"numpy"},
    options={"store_effects"},
    skips_log_likelihood=True,
)
