r"""What the two-part SAR flow models share: each part's separable filter.

.. math::

    \eta^z_t = (L_{z,o} \otimes L_{z,d})^{-1}(X_{z,t}\beta_z + C_z) + \tau_{z,t},
    \qquad
    \eta_t = (L_o \otimes L_d)^{-1}(X_t\beta + C) + \tau_t + o_t,

:math:`L_{z,k} = I - \rho_{z,k}W_z` and :math:`L_k = I - \rho_k W`.
:class:`TwoPartFlowMixin` fits them and computes their impacts;
:class:`~neighbayes.models._mixins._two_part_count.TwoPartCountMixin` builds the
PyMC model and one draw's predictors.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from ..._backends.sampler_helpers import select_backend
from ..._lazy_deps import pm, xr
from ..._sparse_lu import kron_solve_matrix
from .._mixins._two_part_count import TwoPartCountMixin
from ._flow import FlowModel


class TwoPartFlowMixin(TwoPartCountMixin):
    """Fitting and impacts of a separable flow with a zero part and a count part.

    Subclasses name their samplers in ``_flow_chain`` and ``_flow_chains_jax``.
    """

    _DESIGNS = {"separable": {"_flow_filter": "separable"}}
    _zero_part = True
    _effects_equation = "count"
    # The zero part's design under its effects, which only the hurdle has.
    _sel_keep = None
    _sel_mundlak_names = ()

    # ------------------------------------------------------------------
    # The filter
    # ------------------------------------------------------------------

    def _part_weights(self, zero: bool) -> sp.csr_matrix:
        return self._W_zero_sparse if zero else self._W_sparse

    def _pymc_filter(self, b, zero: bool = False):
        from ..._ops import KroneckerFlowSolveMatrixOp

        suffix = "_zero" if zero else ""
        bounds = self._rho_bounds(suffix)
        rho_d = pm.Uniform(f"rho_d{suffix}", *bounds)
        rho_o = pm.Uniform(f"rho_o{suffix}", *bounds)
        pm.Deterministic(f"rho_w{suffix}", -rho_d * rho_o)
        solve = KroneckerFlowSolveMatrixOp(self._part_weights(zero), self._n)
        shape = (self._T, self._N)
        return pt.reshape(solve(rho_d, rho_o, pt.reshape(b, shape).T).T, (-1,))

    def _filter_at(self, g: int, b: np.ndarray, zero: bool = False) -> np.ndarray:
        suffix = "_zero" if zero else ""
        eye, W = sp.eye(self._n, format="csr"), self._part_weights(zero)
        L_d, L_o = (
            (eye - self._flat_draw(f"{name}{suffix}")[g] * W).tocsr()
            for name in ("rho_d", "rho_o")
        )
        B = b.reshape(self._T, self._N).T
        return kron_solve_matrix(L_o, L_d, B, self._n).T.reshape(-1)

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
        ``store_effects`` keeps every draw of the pair effects (default: when they
        fit in about 500 MB).  ``idata_kwargs={"log_likelihood": True}`` stores
        the pointwise log-likelihood of the counts.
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
        run = dict(
            draws=draws,
            tune=tune,
            progressbar=progressbar,
            log_likelihood=bool((idata_kwargs or {}).get("log_likelihood", False)),
        )
        model = self._gibbs_data() | dict(
            W=self._W_sparse.tocsc(),
            W_zero=self._W_zero_sparse.tocsc(),
            T=self._T,
            priors=self._count_priors(),
            **self._effect_args(self._count_fe_priors()),
        )
        if self._zero_effects:
            model |= self._effect_args(self._sel_fe_priors(), "_zero")
        if self._resolve_gibbs_backend(backend, jax=True) == "jax":
            results = self._flow_chains_jax(
                **model,
                **self._jax_run(store_effects, chains, random_seed, **run),
            )
        else:
            results = self._run_count_chains(
                self._flow_chain(model, tune),
                chains=chains,
                random_seed=random_seed,
                n_jobs=n_jobs,
                store_effects=store_effects,
                **run,
            )
        return self._assemble_count_idata(results)

    def _jax_run(
        self, store_effects, chains, random_seed, draws, log_likelihood, **run
    ) -> dict:
        """The JAX runners' controls."""
        from ...samplers._utils._seeds import jax_chain_seeds

        return dict(
            run,
            seeds=jax_chain_seeds(random_seed, chains),
            draws=draws,
            store_log_lik=log_likelihood,
            keep_group_draws=self._store_group_draws(store_effects, chains, draws),
        )

    def _effect_args(self, fp: dict, suffix: str = "") -> dict:
        """One part's pair effects, ``(mean, starting sd, sd's prior scale)``, and
        period effects, ``(mean, sd, number)``."""
        pairs = periods = None
        if self._fe_groups:
            scale = fp["effect_sd_scale"]
            pairs = (fp["effect_mu"], scale, scale)
        if self._fe_periods:
            periods = (fp["time_effect_mu"], fp["time_effect_sigma"], self._n_tau)
        return {f"pair_effects{suffix}": pairs, f"period_effects{suffix}": periods}

    # ------------------------------------------------------------------
    # Impacts
    # ------------------------------------------------------------------

    def _gamma_layout(self, posterior) -> np.ndarray:
        """Posterior ``beta_zero`` in the full flow-design layout (absorbed columns NaN)."""
        gamma = posterior["beta_zero"].values.reshape(-1, len(self._sel_feature_names))
        gamma = gamma[:, : gamma.shape[1] - len(self._sel_mundlak_names)]
        if self._sel_keep is None:
            return gamma
        full = np.full((gamma.shape[0], len(self._sel_design_feature_names)), np.nan)
        full[:, self._sel_keep] = gamma
        return full

    def _compute_impacts_posterior(self, draws: Optional[int] = None) -> dict:
        if self._idata is None:
            raise RuntimeError("Model has not been fit yet. Call fit() first.")
        post = self._idata.posterior
        zero = self._effects_equation == "zero"
        suffix = "_zero" if zero else ""
        return self._compute_flow_effects_kron(
            post[f"rho_d{suffix}"].values.reshape(-1),
            post[f"rho_o{suffix}"].values.reshape(-1),
            self._gamma_layout(post) if zero else self._beta_layout(post),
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

        ``equation="count"`` (default) on the count part's log-mean, ``"zero"`` on
        the zero part's log-odds, available when its design is the flow design
        (``X_zero=None``).  Other arguments as :meth:`FlowModel.impacts`.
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
