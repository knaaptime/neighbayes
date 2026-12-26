r"""The zero-inflated NB2 panel without spatial dependence.

.. math::

    z_{it} &\sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(X_{z,it} \beta_z)), \\
    \eta_t &= X_t \beta + c + \tau_t, \qquad
    y_{it} \mid z_{it} = 1 \sim \mathrm{NB2}(e^{\eta_{it}}, \alpha),
    \quad y_{it} \mid z_{it} = 0 = 0,

stacked time-first over ``T`` periods of ``N`` units.  Structural zeros are per
period; ``X_zero`` may vary over time (add period dummies to it for period
effects in the zero part).  ``unit_effects="random"`` and ``time_effects=True``
set random unit effects and period effects on the **count** part only; the
zero part has none (a unit effect there would compete with the zero
process for the same information).  ``β_z`` is the posterior's ``beta_zero``.

:class:`ZINB` is the aspatial baseline of :class:`~neighbayes.models.SARZINB`'s
panel, and is implemented for panels only.  It defaults to the Pólya–Gamma Gibbs
sampler of :mod:`neighbayes.samplers.zinb._panel`; ``sampler="nuts"`` fits the
same model in PyMC.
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
from .._mixins._designs import CountDesigns
from .._mixins._zero_part import ZeroPartMixin
from .._mixins._zinb import ZINBMixin
from ..base import SpatialModel
from ..priors import PanelZINBPriors


class ZINB(CountDesigns, ZINBMixin, ZeroPartMixin, CountPanelFEMixin, SpatialModel):
    """Zero-inflated negative binomial panel without spatial dependence.

    Implemented for panels only: pass ``time_col`` (formula mode) or ``T``
    (matrix mode).  The arguments are :class:`~neighbayes.models.SARZINB`'s;
    ``W`` (``N × N``) is required, though the aspatial model does not use it.
    """

    _DESIGNS = {"panel": {}}
    _zero_part = True
    _has_panel = True
    _priors_cls = _panel_priors_cls = PanelZINBPriors
    _gibbs_key: tuple[str, str] | None = ("zinb", "panel")

    def _model_coords(self, extra: Optional[dict] = None) -> dict:
        coords = super()._model_coords(extra)
        coords.update(self._fe_coords())
        coords["coefficient_zero"] = list(self._sel_feature_names)
        return coords

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _fit_gibbs(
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
        """Sample via Pólya–Gamma Gibbs (registry entry ``("zinb", "panel")``)."""
        from ...samplers._utils._beta_prior import append_independent
        from ...samplers._utils._seeds import spawn_chain_seeds
        from ...samplers.gaussian._chain_runner import run_chains
        from ...samplers.zinb._panel import ZINBPriors, run_chain

        fe = self._count_fe_spec()
        fp = self._count_fe_priors()
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        gamma_mu, gamma_cov = self._zinb_gamma_cov()
        n_tau = fe.n_tau
        tau_sd = np.full(n_tau, fp["time_effect_sigma"])
        priors = ZINBPriors(
            gamma_mu=gamma_mu,
            gamma_sigma=np.sqrt(np.diag(gamma_cov)),
            gamma_cov=gamma_cov,
            theta_mu=np.concatenate([beta_mu, np.full(n_tau, fp["time_effect_mu"])]),
            theta_sigma=np.concatenate([np.sqrt(np.diag(beta_cov)), tau_sd]),
            theta_cov=append_independent(beta_cov, tau_sd),
            alpha_sigma=float(self.priors.get("alpha_sigma", 2.5)),
            alpha_nu=float(self.priors.get("alpha_nu", 3.0)),
            alpha_fixed=nb_alpha_fixed(self.priors),
        )
        keep_groups = self._store_group_draws(
            store_effects, chains, draws // max(thin, 1)
        )
        y = self._y.astype(np.float64)
        X = np.asarray(self._X, dtype=np.float64)
        Z = np.asarray(self._Z, dtype=np.float64)

        def _chain_fn(chain_id, seed, progress_manager=None, chain_id_kw=0):
            return run_chain(
                y,
                X,
                Z,
                fe,
                priors,
                draws,
                tune,
                thin=thin,
                rng=np.random.default_rng(seed),
                chain_id=chain_id,
                progress_manager=progress_manager,
                store_log_lik=log_likelihood,
                store_group_draws=keep_groups,
                offset=self._offset,
            )

        seeds = (
            spawn_chain_seeds(random_seed, chains) if random_seed is not None else None
        )
        results = run_chains(
            chain_fn=_chain_fn,
            n_chains=chains,
            seeds=seeds,
            n_jobs=n_jobs,
            progressbar=progressbar,
            parallel=n_jobs != 1,
            draws=draws,
            tune=tune,
            model_type=type(self).__name__,
            timeout=None,
        )
        return self._assemble_count_idata(
            results,
            [],
            keep_groups,
            log_likelihood,
            extra={"beta_zero": ("coefficient_zero", self._sel_feature_names)},
        )

    def _build_pymc_model(self) -> pm.Model:
        """The same model and priors in PyMC."""
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        gamma_mu, gamma_cov = self._zinb_gamma_cov()
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        Z_t = pt.as_tensor_variable(self._Z.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            beta = beta_prior_rv("beta", beta_mu, beta_cov, dims="coefficient")
            gamma = beta_prior_rv(
                "beta_zero", gamma_mu, gamma_cov, dims="coefficient_zero"
            )
            inner, outer = self._pymc_fe_terms()
            eta_cnt = self._with_offset(pt.dot(X_t, beta) + inner + outer)
            eta_sel = pt.dot(Z_t, gamma)
            alpha = nb_alpha_rv(
                nb_alpha_fixed(self.priors),
                float(self.priors.get("alpha_nu", 3.0)),
                float(self.priors.get("alpha_sigma", 2.5)),
            )
            pm.ZeroInflatedNegativeBinomial(
                "obs",
                psi=pm.math.sigmoid(eta_sel),
                mu=pt.exp(eta_cnt),
                alpha=alpha,
                observed=self._y_int_vec,
            )
        return model

    # ------------------------------------------------------------------
    # Per-draw linear predictors
    # ------------------------------------------------------------------

    def _part_etas(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """``(η_sel, η_cnt)`` at draw ``g``.

        With the unit effects stored only as a summary
        (``store_effects=False``), their posterior mean stands in.
        """
        post = self._idata.posterior
        gamma = self._flat_draw("beta_zero")[g]
        beta = self._flat_draw("beta")[g]
        eta_sel = self._Z @ gamma
        eta_cnt = self._X @ beta
        if self._fe_groups:
            if self._effect_name() in post.data_vars:
                c = self._flat_draw(self._effect_name())[g]
            else:
                c = self._idata[self._effect_name("_summary")]["mean"].values
            eta_cnt = eta_cnt + np.asarray(c)[self._row_group]
        if self._fe_periods:
            eta_cnt = eta_cnt + self._D_tau @ self._flat_draw("time_effect")[g]
        return eta_sel, self._with_offset(eta_cnt)


def _run_zinb_panel(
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
    """Registry runner for the ZINB panels: a thin adapter over ``_fit_gibbs``."""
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
    "zinb",
    "panel",
    run=_run_zinb_panel,
    backends={"numpy"},
    options={"store_effects"},
    skips_log_likelihood=True,
)
