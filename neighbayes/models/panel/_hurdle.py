r"""The hurdle NB2 panel without spatial dependence.

.. math::

    P(y_{it} > 0) &= \mathrm{logit}^{-1}(X_{z,it}\beta_z + c_{z,i} + \tau_{z,t}), \\
    \eta_t &= X_t\beta + c + \tau_t, \qquad
    y_{it} \mid y_{it} > 0 \sim \mathrm{NB2}(e^{\eta_{it}}, \alpha)
    \text{ truncated at } 0,

stacked time-first over ``T`` periods of ``N`` units.  ``unit_effects="random"``
and ``time_effects=True`` set unit and period effects on **both** parts.  In the
zero part a unit effect absorbs
each unit's baseline chance of a positive count, so ``β_z`` is identified from
within-unit switches between zero and positive periods (units that never
switch carry no information on ``β_z`` and their effects are bounded by the
prior); in the count part it absorbs each unit's usual volume.  The parts
share no parameters (linking them through correlated unit effects is a planned
extension), so the posterior factorizes.  ``β_z`` is the posterior's
``beta_zero``.

:class:`HurdleNegBin` is the aspatial baseline of
:class:`~neighbayes.models.SARHurdleNegBin`'s panel, and is implemented for
panels only.  It defaults to the Pólya–Gamma Gibbs sampler of
:mod:`neighbayes.samplers.hurdle._panel`; ``sampler="nuts"`` fits the same
model in PyMC.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytensor.tensor as pt

from ..._lazy_deps import pm, xr
from ...samplers import hurdle as _hurdle  # noqa: F401  (registers the runners)
from .._base._nb import nb_alpha_rv
from .._base._shared import beta_prior_rv
from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import CountDesigns
from .._mixins._hurdle import HurdleMixin
from .._mixins._zero_part import ZeroPartMixin
from ..base import SpatialModel
from ..priors import PanelHurdlePriors


class HurdleNegBin(
    CountDesigns, HurdleMixin, ZeroPartMixin, CountPanelFEMixin, SpatialModel
):
    """Hurdle negative binomial panel without spatial dependence.

    Implemented for panels only: pass ``time_col`` (formula mode) or ``T``
    (matrix mode).  The arguments are
    :class:`~neighbayes.models.SARHurdleNegBin`'s; ``W`` (``N × N``) is
    required, though the aspatial model does not use it.
    """

    _DESIGNS = {"panel": {}}
    _zero_part = True
    _needs_positive = True
    _has_panel = True
    _priors_cls = _panel_priors_cls = PanelHurdlePriors
    _gibbs_key: tuple[str, str] | None = ("hurdle", "panel")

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
        """Sample via Pólya–Gamma Gibbs (registry entry ``("hurdle", "panel")``)."""
        from ...samplers._utils._beta_prior import append_independent
        from ...samplers._utils._seeds import spawn_chain_seeds
        from ...samplers.gaussian._chain_runner import run_chains
        from ...samplers.hurdle._panel import HurdlePriors, run_chain

        fe_cnt, fe_bin = self._count_fe_spec(), self._sel_fe_spec()
        fp, sp_ = self._count_fe_priors(), self._sel_fe_priors()
        beta_mu, beta_cov = self._hurdle_beta_cov(self._X, self._feature_names)
        gamma_mu, gamma_cov = self._hurdle_gamma_cov(self._Z, self._sel_feature_names)
        a_sigma, a_nu, a_fixed = self._hurdle_alpha()
        n_tau = fe_cnt.n_tau
        tau_sd_b = np.full(n_tau, sp_["time_effect_sigma"])
        tau_sd_c = np.full(n_tau, fp["time_effect_sigma"])
        priors = HurdlePriors(
            gamma_mu=np.concatenate([gamma_mu, np.full(n_tau, sp_["time_effect_mu"])]),
            gamma_sigma=np.concatenate([np.sqrt(np.diag(gamma_cov)), tau_sd_b]),
            gamma_cov=append_independent(gamma_cov, tau_sd_b),
            theta_mu=np.concatenate([beta_mu, np.full(n_tau, fp["time_effect_mu"])]),
            theta_sigma=np.concatenate([np.sqrt(np.diag(beta_cov)), tau_sd_c]),
            theta_cov=append_independent(beta_cov, tau_sd_c),
            alpha_sigma=a_sigma,
            alpha_nu=a_nu,
            alpha_fixed=a_fixed,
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
                fe_cnt,
                fe_bin,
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
            sel_effects=True,
        )

    def _build_pymc_model(self) -> pm.Model:
        """The same model and priors in PyMC."""
        beta_mu, beta_cov = self._hurdle_beta_cov(self._X, self._feature_names)
        gamma_mu, gamma_cov = self._hurdle_gamma_cov(self._Z, self._sel_feature_names)
        a_sigma, a_nu, a_fixed = self._hurdle_alpha()
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        Z_t = pt.as_tensor_variable(self._Z.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            beta = beta_prior_rv("beta", beta_mu, beta_cov, dims="coefficient")
            gamma = beta_prior_rv(
                "beta_zero", gamma_mu, gamma_cov, dims="coefficient_zero"
            )
            inner_c, outer_c = self._pymc_fe_terms()
            inner_b, outer_b = self._pymc_fe_terms(True, self._sel_fe_priors())
            eta_c = self._with_offset(pt.dot(X_t, beta) + inner_c + outer_c)
            eta_b = pt.dot(Z_t, gamma) + inner_b + outer_b
            alpha = nb_alpha_rv(a_fixed, a_nu, a_sigma)
            pm.HurdleNegativeBinomial(
                "obs",
                psi=pm.math.sigmoid(eta_b),
                mu=pt.exp(eta_c),
                alpha=alpha,
                observed=self._y_int_vec,
            )
        return model

    # ------------------------------------------------------------------
    # Per-draw linear predictors
    # ------------------------------------------------------------------

    def _part_etas(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """``(η_b, η_c)`` at draw ``g``.

        With the unit effects stored only as a summary
        (``store_effects=False``), their posterior mean stands in.
        """
        eta_b = self._Z @ self._flat_draw("beta_zero")[g]
        eta_c = self._X @ self._flat_draw("beta")[g]
        return (
            eta_b + sum(self._effects_at(g, True)),
            self._with_offset(eta_c + sum(self._effects_at(g, False))),
        )
