r"""The SAR hurdle negative binomial flow model (separable).

.. math::

    \eta_{z,t} &= (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z
        + \tau_{z,t} + C_z, \qquad
    P(y > 0) = \mathrm{logit}^{-1}(\eta_z), \\
    \eta^{\mathrm{c}}_t &= (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C, \qquad
    y \mid y > 0 \sim \mathrm{NB2}(e^{\eta^{\mathrm{c}}}, \alpha)
    \text{ truncated at } 0,

with :math:`L_{z,k} = I - \rho_{z,k} W_z` and
:math:`L_k^{\rho} = I - \rho_k W`.  A panel's pair and period effects enter
**both** parts.  The zero part is fit to the observed ``d = 1(y > 0)``,
so unlike the flow ZINB it is identified on sparse flows; the price is that a
zero is not split into "closed" and "open but quiet".
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from ..._backends.sampler_helpers import select_backend
from ..._lazy_deps import pm, xr
from ..._sparse_lu import kron_solve_matrix
from .._base._nb import nb_alpha_rv
from .._base._shared import beta_prior_rv
from .._mixins._designs import FlowCountDesigns
from .._mixins._hurdle import HurdleMixin
from ..priors import FlowPanelHurdlePriors
from ._count import _FlowCount
from ._flow import FlowModel


class SARHurdleNegBinFlow(FlowCountDesigns, HurdleMixin, _FlowCount, FlowModel):
    r"""Reduced-form SAR hurdle negative binomial flow model (separable).

    .. math::

        \eta_{z,t} = (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z
        + \tau_{z,t} + C_z,
        \qquad
        \eta^{\mathrm{c}}_t = (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C,

    ``P(y > 0) = logit⁻¹(η_z)`` and ``y | y > 0`` a zero-truncated NB2 with
    log-mean ``η^c``, for each of ``T`` periods (``T=1`` the cross-section).
    Implemented as the separable flow only: pass ``separable=True``.
    ``pair_effects="random"`` and ``time_effects=True`` set pair and period
    effects on **both** parts: in the zero part a pair effect absorbs the pair's baseline chance of
    any flow, so ``β_z`` is identified from the weeks in which a pair switches
    between zero and positive; in the count part it absorbs the pair's usual
    volume.  The parts share no parameters.  ``ρ_{z,d}``, ``ρ_{z,o}``, ``β_z``
    are the posterior's ``rho_d_zero``, ``rho_o_zero``, ``beta_zero``.

    Sampling: ``fit()`` runs the structured ``n × n`` Pólya–Gamma sweep
    (:mod:`neighbayes.samplers.hurdle._flow_structured`), on NumPy or
    ``backend="jax"``; ``sampler="nuts"`` fits the same model in PyMC.

    Parameters
    ----------
    y, X, W, T, pair_effects, time_effects, col_names, k, shared_od_covariates
        As :class:`SARNegBinFlow` with ``separable=True``.
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part design, time-first stacked ``(n²·T, p)``.  Default: ``X``
        (then the zero part's flow impacts are available).
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        ``n × n`` zero-part weights.  Default: ``W``.
    priors : dict, optional
        See :class:`~neighbayes.models.priors.FlowPanelHurdlePriors`; the count
        priors are centered on the positive flows.
    """

    _priors_cls = FlowPanelHurdlePriors
    _DESIGNS = {"separable": {"_flow_filter": "separable"}}
    _zero_part = True
    _needs_positive = True
    _effects_equation = "count"

    def _init_separable(self) -> None:
        self._binary_effects_design(self._N, self._T)

    def _model_coords(self, extra: Optional[dict] = None) -> dict:
        coords = super()._model_coords(extra)
        coords["coefficient_zero"] = list(self._sel_feature_names)
        return coords

    # ------------------------------------------------------------------
    # Priors
    # ------------------------------------------------------------------

    def _hurdle_flow_priors(self):
        from types import SimpleNamespace

        beta_mu, beta_cov = self._hurdle_beta_cov(self._X, self._feature_names)
        gamma_mu, gamma_cov = self._hurdle_gamma_cov(self._Z, self._sel_feature_names)
        a_sigma, a_nu, a_fixed = self._hurdle_alpha()
        return SimpleNamespace(
            beta_mu=beta_mu,
            beta_sigma=np.sqrt(np.diag(beta_cov)),
            beta_cov=beta_cov,
            gamma_mu=gamma_mu,
            gamma_sigma=np.sqrt(np.diag(gamma_cov)),
            gamma_cov=gamma_cov,
            alpha_sigma=a_sigma,
            alpha_nu=a_nu,
            alpha_fixed=a_fixed,
            rho_bounds=(
                float(self.priors.get("rho_lower", -0.999)),
                float(self.priors.get("rho_upper", 0.999)),
            ),
            lam_bounds=(
                float(self.priors.get("rho_lower_zero", -0.999)),
                float(self.priors.get("rho_upper_zero", 0.999)),
            ),
        )

    def _fe_args(self, fp: dict):
        pair = self._pair_args(fp) if self._fe_groups else None
        periods = (
            (fp["time_effect_mu"], fp["time_effect_sigma"], self._n_tau)
            if self._fe_periods
            else None
        )
        return pair, periods

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def fit(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        *,
        sampler: str = "gibbs",
        backend: str | None = None,
        progressbar: bool = True,
        n_jobs: int = -1,
        idata_kwargs: Optional[dict] = None,
        store_effects: Optional[bool] = None,
        **sample_kwargs,
    ) -> xr.DataTree:
        """Sample the posterior: structured Gibbs (default) or ``sampler="nuts"``.

        ``backend="auto"`` (default) takes JAX when the ``backend`` extra is installed, else
        NumPy; ``"numpy"`` or ``"jax"`` pins one, and NUTS takes ``"pymc"``
        (its default), ``"nutpie"``, ``"numpyro"`` or ``"blackjax"``.
        ``store_effects`` keeps every draw of both halves' pair effects
        (default: when they fit in about 500 MB).  ``idata_kwargs=
        {"log_likelihood": True}`` stores the pointwise hurdle log-likelihood.
        """
        backend = select_backend(sampler, backend, sample_kwargs)
        if sampler == "nuts":
            return FlowModel.fit(
                self,
                draws=draws,
                tune=tune,
                chains=chains,
                random_seed=random_seed,
                progressbar=progressbar,
                idata_kwargs=idata_kwargs,
                backend=backend,
                **sample_kwargs,
            )
        if sample_kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(sample_kwargs)}")
        return self._fit_gibbs_hurdle(
            backend=self._resolve_gibbs_backend(backend, jax=True),
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=random_seed,
            progressbar=progressbar,
            n_jobs=n_jobs,
            log_likelihood=bool((idata_kwargs or {}).get("log_likelihood", False)),
            store_effects=store_effects,
        )

    def _fit_gibbs_hurdle(
        self,
        *,
        backend: str,
        draws: int,
        tune: int,
        chains: int,
        random_seed: Optional[int],
        progressbar: bool,
        n_jobs: int,
        log_likelihood: bool,
        store_effects: Optional[bool],
    ) -> xr.DataTree:
        from ...samplers._utils._seeds import seed_sequence_to_int, spawn_chain_seeds
        from ...samplers.gaussian._chain_runner import run_chains
        from ...samplers.hurdle._flow_structured import run_chain_hurdle_flow_structured

        pr = self._hurdle_flow_priors()
        pair, periods = self._fe_args(self._count_fe_priors())
        sel_pair, sel_periods = self._fe_args(self._sel_fe_priors())
        keep_groups = self._store_group_draws(store_effects, chains, draws)
        y = self._y_int_vec.astype(np.float64)
        X = np.asarray(self._X, dtype=np.float64)
        Z = np.asarray(self._Z, dtype=np.float64)
        W_csc, W_zero_csc = self._W_sparse.tocsc(), self._W_zero_sparse.tocsc()
        scalars = ["rho_d", "rho_o", "rho_w", "rho_d_zero", "rho_o_zero", "rho_w_zero"]
        extra = {"beta_zero": ("coefficient_zero", self._sel_feature_names)}
        fe_kwargs = dict(
            pair_effects=pair,
            period_effects=periods,
            sel_pair_effects=sel_pair,
            sel_period_effects=sel_periods,
        )

        if backend == "jax":
            from ...samplers.hurdle._flow_structured_jax import (
                run_chains_jax_hurdle_flow_structured,
            )

            int_seeds = [
                seed_sequence_to_int(s) for s in spawn_chain_seeds(random_seed, chains)
            ]
            results = run_chains_jax_hurdle_flow_structured(
                y, X, Z, W_csc, W_zero_csc, self._n, self._T, pr, draws, tune,
                keep_group_draws=keep_groups, jax_seeds=int_seeds,
                store_log_lik=log_likelihood, **fe_kwargs,
                progressbar=progressbar, offset=self._offset,
            )  # fmt: skip
        else:

            def _chain_fn(chain_id, seed, progress_manager=None, chain_id_kw=0):
                return run_chain_hurdle_flow_structured(
                    y, X, Z, W_csc, W_zero_csc, self._n, self._T, pr, draws, tune,
                    rho_bounds=pr.rho_bounds, lam_bounds=pr.lam_bounds,
                    rng=np.random.default_rng(seed), chain_id=chain_id,
                    progress_manager=progress_manager, store_log_lik=log_likelihood,
                    store_group_draws=keep_groups, **fe_kwargs, offset=self._offset,
                )  # fmt: skip

            seeds = (
                spawn_chain_seeds(random_seed, chains)
                if random_seed is not None
                else None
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
            results, scalars, keep_groups, log_likelihood, extra=extra, sel_effects=True
        )

    def _build_pymc_model(self) -> pm.Model:
        """The same hurdle and priors as the Gibbs path, in PyMC."""
        from ..._ops import KroneckerFlowSolveMatrixOp

        pr = self._hurdle_flow_priors()
        n, N, T = self._n, self._N, self._T
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        Z_t = pt.as_tensor_variable(self._Z.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            rho_d = pm.Uniform("rho_d", *pr.rho_bounds)
            rho_o = pm.Uniform("rho_o", *pr.rho_bounds)
            pm.Deterministic("rho_w", -rho_d * rho_o)
            lam_d = pm.Uniform("rho_d_zero", *pr.lam_bounds)
            lam_o = pm.Uniform("rho_o_zero", *pr.lam_bounds)
            pm.Deterministic("rho_w_zero", -lam_d * lam_o)
            beta = beta_prior_rv("beta", pr.beta_mu, pr.beta_cov, dims="coefficient")
            gamma = beta_prior_rv(
                "beta_zero", pr.gamma_mu, pr.gamma_cov, dims="coefficient_zero"
            )
            inner_c, outer_c = self._pymc_fe_terms()
            inner_b, outer_b = self._pymc_fe_terms(True, self._sel_fe_priors())
            Xb = pt.reshape(pt.dot(X_t, beta) + inner_c, (T, N)).T
            Zg = pt.reshape(pt.dot(Z_t, gamma) + inner_b, (T, N)).T
            eta_c = pt.reshape(
                KroneckerFlowSolveMatrixOp(self._W_sparse, n)(rho_d, rho_o, Xb).T,
                (N * T,),
            )
            eta_b = pt.reshape(
                KroneckerFlowSolveMatrixOp(self._W_zero_sparse, n)(lam_d, lam_o, Zg).T,
                (N * T,),
            )
            eta_c = self._with_offset(eta_c + outer_c)
            eta_b = eta_b + outer_b
            alpha = nb_alpha_rv(pr.alpha_fixed, pr.alpha_nu, pr.alpha_sigma)
            pm.HurdleNegativeBinomial(
                "obs",
                psi=pm.math.sigmoid(eta_b),
                mu=pt.exp(eta_c),
                alpha=alpha,
                observed=self._y_int_vec,
            )
        return model

    # ------------------------------------------------------------------
    # Per-draw predictors and impacts
    # ------------------------------------------------------------------

    def _kron_eta(self, W, rd: float, ro: float, b: np.ndarray) -> np.ndarray:
        n, N, T = self._n, self._N, self._T
        I_n = sp.eye(n, format="csr", dtype=np.float64)
        Ld = (I_n - rd * W).tocsr()
        Lo = (I_n - ro * W).tocsr()
        return kron_solve_matrix(Lo, Ld, b.reshape(T, N).T, n).T.reshape(-1)

    def _part_etas(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """``(η_b, η_c)`` at draw ``g`` (pair-effect posterior means if summarized)."""
        f = self._flat_draw
        inner_b, outer_b = self._effects_at(g, True)
        inner_c, outer_c = self._effects_at(g, False)
        eta_b = self._kron_eta(
            self._W_zero_sparse,
            float(f("rho_d_zero")[g]),
            float(f("rho_o_zero")[g]),
            self._Z @ f("beta_zero")[g] + inner_b,
        )
        eta_c = self._kron_eta(
            self._W_sparse,
            float(f("rho_d")[g]),
            float(f("rho_o")[g]),
            self._X @ f("beta")[g] + inner_c,
        )
        return eta_b + outer_b, self._with_offset(eta_c + outer_c)

    def _gamma_layout(self, posterior) -> np.ndarray:
        """Posterior ``beta_zero`` in the full flow-design layout (absorbed columns NaN)."""
        gamma = posterior["beta_zero"].values.reshape(-1, len(self._sel_feature_names))
        n_mundlak = len(self._sel_mundlak_names)
        if n_mundlak:
            gamma = gamma[:, : gamma.shape[1] - n_mundlak]
        if self._sel_keep is None:
            return gamma
        full = np.full((gamma.shape[0], len(self._sel_design_feature_names)), np.nan)
        full[:, self._sel_keep] = gamma
        return full

    def _compute_impacts_posterior(self, draws: Optional[int] = None) -> dict:
        if self._idata is None:
            raise RuntimeError("Model has not been fit yet. Call fit() first.")
        post = self._idata.posterior
        if self._effects_equation == "zero":
            return self._compute_flow_effects_kron(
                post["rho_d_zero"].values.reshape(-1),
                post["rho_o_zero"].values.reshape(-1),
                self._gamma_layout(post),
                draws=draws,
            )
        return self._compute_flow_effects_kron(
            post["rho_d"].values.reshape(-1),
            post["rho_o"].values.reshape(-1),
            self._beta_layout(post),
            draws=draws,
        )

    def impacts(
        self,
        equation: str = "count",
        draws: Optional[int] = None,
        return_posterior_samples: bool = False,
        ci: float = 0.95,
        mode: str = "auto",
    ):
        """Origin, destination, intraunit and network impacts for one part.

        ``equation="count"`` (default) on the count part's log-mean through
        ``ρ``; ``"zero"`` on the zero part's log-odds of any flow through
        ``rho_zero`` and ``beta_zero``, available when the zero part's design
        is the flow design (``X_zero=None``).  Other arguments as
        :meth:`FlowModel.impacts`.
        """
        if equation not in ("count", "zero"):
            raise ValueError(f"equation must be 'count' or 'zero', got {equation!r}")
        if equation == "zero" and not self._sel_is_X:
            raise NotImplementedError(
                "Zero-part flow impacts need the flow design layout; they are "
                "available when the model is built with X_zero=None (X_zero = X)."
            )
        self._effects_equation = equation
        try:
            return FlowModel.impacts(
                self,
                draws=draws,
                return_posterior_samples=return_posterior_samples,
                ci=ci,
                mode=mode,
            )
        finally:
            self._effects_equation = "count"
