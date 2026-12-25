r"""Spatial autoregressive negative binomial: the latent SAR, or the reduced form.

The unmarked ``SARNegBin`` is the latent SAR (ADR 0004), which propagates the
negative binomial's own gamma disturbance through the multiplier
(:mod:`._latent_negbin`).  ``latent=False`` is the reduced form, the field's
spatial lag model of counts (Lambert, Brown and Florax 2010): spatial
dependence enters only through the mean propagator :math:`(I - \rho W)^{-1}`
and overdispersion through the dispersion :math:`\alpha`, no disturbance
propagating,

.. math::

    y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \qquad
    \mu = \exp(\eta), \qquad
    \eta = (I - \rho W)^{-1} X \beta.

Sampling the reduced form
-------------------------
Two samplers are available:

* **Pólya-Gamma Gibbs** (default): call
  :meth:`fit() <fit>` or :meth:`fit(sampler="gibbs") <fit>`.
  Each sweep performs one Pólya-Gamma augmentation step, one
  conjugate-Gaussian update for :math:`\beta`, one 1-D adaptive
  slice sample for :math:`\rho`, and one 1-D slice sample for
  :math:`\log\alpha`.

* **NUTS**: call :meth:`fit(sampler="nuts") <fit>`.
  Builds a PyMC model with the reduced-form likelihood and the
  log-determinant Jacobian :math:`\log|I - \rho W|`, then samples
  with NUTS.

Given time it is a panel (:mod:`..panel._count`), which takes random unit
effects inside the filter.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pytensor.tensor as pt

from ..._lazy_deps import pm, xr
from ..._sparse_lu import CachedSparseSolver
from ...samplers._utils._idata import gibbs_to_inference_data
from ...samplers._utils._profile_start import ProfileStart, intercept_column
from ...samplers.count_panel._core import CountPanelFE, CountPanelPriors, run_chain
from ...samplers.count_panel._filters import SARFilter
from ...samplers.gaussian._chain_runner import run_chains
from ...samplers.negbin_reduced import ReducedGibbsPriors  # registers the Gibbs entry
from ...samplers.negbin_reduced._core import (
    _KRYLOV_DEGREE_DEFAULT,
    _KRYLOV_DMAX_DEFAULT,
    pg_information_ratio,
    warn_pg_information,
)
from .._base._nb import nb_alpha_fixed, nb_alpha_rv
from .._base._shared import beta_prior_rv
from .._mixins._designs import CountDesigns
from ..base import SpatialModel
from ..panel._count import _CountPanel
from ..priors import PanelCountPriors, SARNegBinPriors
from ._latent_negbin import LatentNegBinMixin


class SARNegBin(CountDesigns, LatentNegBinMixin, _CountPanel, SpatialModel):
    r"""Bayesian SAR negative binomial: the latent SAR, or the reduced form with ``latent=False``.

    The latent SAR's multiplier propagates the negative binomial's own
    disturbance as well as the covariates:

    .. math::

        y_i \sim \mathrm{Poisson}(e^{\eta_i}), \qquad
        (I - \rho W)\eta = X\beta + \varepsilon, \qquad
        \varepsilon_i = \log\gamma_i,\;
        \gamma_i \sim \mathrm{Gamma}(\alpha, \alpha),

    so that :math:`\rho = 0` is :class:`NegBin`.  It is sampled by an exact
    Gibbs sweep over the log-means (:mod:`neighbayes.samplers.negbin_latent`),
    on JAX by default; there is no NUTS path.  Its pointwise
    log-likelihood integrates each log-mean out given the rest, and its
    impacts are on the log-mean or, ``impacts(scale="count")``, the expected
    count.

    ``latent=False`` is the reduced form,

    .. math::

        y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \qquad
        \mu = \exp(\eta), \qquad
        \eta = (I - \rho W)^{-1} X \beta ,

    whose spatial lag acts on the log-mean only; ``y`` is not transformed, so
    the likelihood carries no :math:`\log|I - \rho W|` Jacobian.  Its
    ``fit()`` defaults to Pólya–Gamma Gibbs, and ``sampler="nuts"`` fits it in
    PyMC.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``.  Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Non-negative integer counts of shape ``(n,)`` (matrix mode).
    X : array-like or pandas.DataFrame, optional
        Design matrix (matrix mode).
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights, ``n × n`` (``N × N`` in a panel), row-standardized.
    priors : dict, optional
        Override default priors: ``beta_mu``, ``beta_sigma`` (default Gelman
        et al. 2008 on the log scale), ``rho_lower``, ``rho_upper``,
        ``alpha_sigma``, ``alpha_nu`` (Half-Student-t on α) and
        ``alpha_fixed`` (hold α; a large value is essentially Poisson).  See
        :class:`~neighbayes.models.priors.SARNegBinPriors`; a panel's are
        :class:`~neighbayes.models.priors.PanelCountPriors`, which add the
        effects' ``unit_effect_mu``, ``unit_effect_sd_scale``,
        ``time_effect_mu`` and ``time_effect_sigma``.
    logdet_method : {"eigenvalue", "cheb", "aaa", "spline", "stochastic"}, optional
        How ``log|I - rho*W|`` is computed over rho: summed over the
        eigenvalues of ``W``; interpolated (Chebyshev, AAA rational, or cubic
        spline) through values from a sparse factorization, exact to the
        interpolant's tolerance; or expanded stochastically with no
        factorization, the one method with sampling error.  ``None`` (default)
        selects from the size and symmetry of ``W``: ``"eigenvalue"`` for
        ``n <= 500``; ``"aaa"`` up to ``n = 60000``
        (``NEIGHBAYES_LOGDET_FACTOR_MAX_N``) unless the factorization's fill-in
        would dominate; ``"stochastic"`` beyond.
    logdet_decomp : {"auto", "chol", "lu"}, default "auto"
        The factorization an interpolating method uses: sparse Cholesky
        (undirected ``W``; scikit-sparse CHOLMOD) or sparse LU (KLU or UMFPACK,
        chosen by the sparsity pattern).  ``"auto"`` takes ``"chol"`` where the
        method has it and ``W`` is undirected, else ``"lu"``.  Ignored by
        ``"eigenvalue"`` and ``"stochastic"``; ``"spline"`` on ``"chol"``
        raises.
    time_col, unit_col : str, optional
        Formula-mode panel: the period and unit columns of ``data``.  Given
        time, the model is a panel (:mod:`neighbayes.models.panel._count`),
        stacked by period, then unit, whose Gibbs sampler integrates β, the
        period effects and the unit effects out of every ρ update.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods.
    unit_effects : {None, "random"}, default None
        A panel's random unit effects inside the filter, ``unit_effect``.  A
        cross-section takes none: one draw per observation is a disturbance,
        not a unit effect.
    time_effects : bool, default False
        A panel's fixed time effects, ``time_effect``.
    mundlak : bool, default False
        Add the unit means of the time-varying columns to a panel's design
        (inside the filter), absorbing a correlation between the unit effects
        and ``X``.  Needs unit effects.
    latent : bool, default True
        The latent SAR; ``False`` fits the reduced form.  As a panel the latent
        SAR takes random unit effects and period effects, both inside the
        filter with the covariates and each period's gamma disturbance; with
        period effects and a row-standardized ``W`` its target carries Lee and
        Yu's (2010) time-effects term, :math:`-T\log(1 - \rho)`, so that the
        period effects are flat on each period's log-mean level.
    """

    _DESIGNS = {
        "static": {},
        "latent": {"_gibbs_key": ("count_latent", "cross_section")},
        "panel": {"_priors_cls": PanelCountPriors, "_gibbs_key": ("count", "panel")},
    }
    # The latent SAR's log-mean impacts and coordinates are the reduced form's.
    _FALLBACK = {"latent": "static"}
    _latent_panel = True
    _latent_default = True

    _priors_cls = SARNegBinPriors
    _gibbs_key: tuple[str, str] | None = ("count", "cross_section")

    # ------------------------------------------------------------------
    # PyMC graph (reduced-form NUTS)
    # ------------------------------------------------------------------
    def _build_pymc_model_static(self) -> pm.Model:
        r"""Build the reduced-form PyMC model for NUTS sampling.

        The model is

        .. math::

            y_i \sim \mathrm{NegBin}(\mu_i, \alpha), \quad
            \mu = \exp(\eta), \quad
            \eta = (I - \rho W)^{-1} X \beta,

        No disturbance propagates: this is the reduced form.

        **No log-determinant Jacobian.**  :math:`\log|I - \rho W|` belongs in
        the Gaussian SAR because there :math:`y` itself is transformed,
        :math:`(I - \rho W) y = X\beta + \varepsilon`, so the change of
        variables contributes :math:`|I - \rho W|`.  Here :math:`y` is not
        transformed at all: the spatial structure enters only through the
        mean, and the likelihood is the plain negative binomial pmf.  Adding
        the term anyway biases :math:`\rho` toward zero, because
        :math:`\log|I - \rho W|` decreases monotonically in :math:`\rho`.
        """
        bounds = self._logdet_bounds
        rho_lower = bounds.rho_min
        rho_upper = bounds.rho_max
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        alpha_sigma = self.priors.get("alpha_sigma", 2.5)
        alpha_nu = self.priors.get("alpha_nu", 3.0)

        with pm.Model(coords=self._model_coords()) as model:
            rho = pm.Uniform("rho", lower=rho_lower, upper=rho_upper)
            beta = beta_prior_rv("beta", beta_mu, beta_cov, dims="coefficient")
            alpha = nb_alpha_rv(nb_alpha_fixed(self.priors), alpha_nu, alpha_sigma)

            # Reduced form: η = (I - ρW)⁻¹ Xβ
            from ..._ops import SparseSARSolveOp

            _sar_solve_op = SparseSARSolveOp(self._W_sparse)
            Xbeta = pt.dot(self._X, beta)
            eta = self._with_offset(_sar_solve_op(rho, Xbeta))
            mu = pm.Deterministic("mu", pt.exp(eta))
            pm.NegativeBinomial("obs", mu=mu, alpha=alpha, observed=self._y_int)

            # Deliberately no log|I - ρW| Potential here: y is not linearly
            # transformed, so there is no change of variables to correct for.
            # See the docstring.

        return model

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def _fit_gibbs_static(
        self,
        *,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
        backend: str = "numpy",
        init_jitter: float = 0.1,
        slice_width: float = 0.4,
        krylov_degree: int = _KRYLOV_DEGREE_DEFAULT,
        krylov_dmax: float = _KRYLOV_DMAX_DEFAULT,
        krylov_reuse: bool = True,
        timeout: float | None = None,
        log_likelihood: bool = False,
    ) -> "xr.DataTree":
        r"""Sample the reduced-form posterior via Pólya-Gamma block Gibbs.

        Parameters
        ----------
        draws, tune, chains : int
            Post-warmup draws, warmup sweeps, and number of chains.
        random_seed : int, optional
            Seed for the per-chain RNGs.  Each chain receives a distinct
            child seed.
        thin : int, default 1
            Keep every ``thin``-th post-warmup draw.
        n_jobs : int, default 1
            Number of parallel worker processes (NumPy path).  ``1`` runs chains
            sequentially (recommended for small problems); ``-1`` uses all
            available CPUs.
        progressbar : bool, default True
            Show per-chain progress bars.
        backend : {"numpy", "jax"}
            Execution backend.  ``"numpy"`` runs the count panel's sweep
            (:mod:`~neighbayes.samplers.count_panel`) on one period; ``"jax"`` runs
            the chains in threads, one compiled program each.
        init_jitter : float, default 0.1
            Std-dev of the Gaussian jitter applied to the profile-loglik
            initial state.
        slice_width : float, default 0.4
            Initial stepping-out width for the ρ slice sampler (JAX path),
            adapted during warmup and fixed for the draws.
        krylov_degree : int, default 12
            Krylov basis degree for the shift-invert polynomial
            approximation of :math:`(I - \rho W)^{-1} X` inside the ρ-slice
            density.
        krylov_dmax : float, default 0.4
            Maximum :math:`|\Delta\rho|` for which the Krylov basis is used.
        krylov_reuse : bool, default True
            Carry the basis from sweep to sweep while ρ stays near its center
            (JAX path; the NumPy path always does).
        timeout : float or None, default None
            Maximum wall-clock seconds to wait for all chains to finish when
            ``n_jobs != 1``; ``None`` waits indefinitely.

        Returns
        -------
        xarray.DataTree
            Posterior draws of ``rho``, ``beta``, ``alpha`` and pointwise
            ``log_likelihood`` for the observed counts.
        """
        n = self._X.shape[0]
        if n < 900:
            warnings.warn(
                f"SAR Negative Binomial models require large samples for "
                f"reliable spatial parameter recovery. With n={n}, "
                f"posterior estimates of ρ and α may be severely "
                f"attenuated. n ≥ 900 is recommended.",
                UserWarning,
                stacklevel=2,
            )

        bounds = self._logdet_bounds
        lower, upper = float(bounds.rho_min), float(bounds.rho_max)
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        beta_sigma = np.sqrt(np.diag(beta_cov))
        dispersion = dict(
            alpha_sigma=self.priors.get("alpha_sigma", 2.5),
            alpha_nu=self.priors.get("alpha_nu", 3.0),
            alpha_fixed=nb_alpha_fixed(self.priors),
        )
        X = np.ascontiguousarray(self._X, dtype=np.float64)
        log_y = np.log(self._y + 0.5) - (0.0 if self._offset is None else self._offset)
        profile = ProfileStart(log_y, X, self._W_sparse, lower, upper)
        seeds = np.random.default_rng(random_seed).integers(0, 2**31, size=chains)
        seeds = [int(s) for s in seeds]

        if backend == "jax":
            from ...samplers.negbin_reduced._jax import run_chains_jax_reduced

            results = run_chains_jax_reduced(
                y=self._y,
                X=X,
                W_sparse=self._W_sparse,
                priors=ReducedGibbsPriors(
                    beta_mu=beta_mu,
                    beta_sigma=beta_sigma,
                    beta_cov=beta_cov,
                    rho_lower=lower,
                    rho_upper=upper,
                    **dispersion,
                ),
                inits=[
                    profile.draw(np.random.default_rng(s), init_jitter) for s in seeds
                ],
                draws=draws,
                tune=tune,
                thin=thin,
                jax_seeds=seeds,
                progressbar=progressbar,
                intercept_col=intercept_column(X),
                krylov_degree=krylov_degree,
                krylov_dmax=krylov_dmax,
                slice_width=slice_width,
                krylov_reuse=krylov_reuse,
                store_log_lik=log_likelihood,
                offset=self._offset,
            )
            # The PG augmentation's tightness, at each chain's first kept draw.
            solver = CachedSparseSolver([self._W_sparse], n)
            for r in results:
                eta = solver.solve([-r["rho"][0]], X @ r["beta"][0])
                r["pg_information_ratio"] = pg_information_ratio(
                    self._y, eta, float(r["alpha"][0])
                )
        else:
            priors = CountPanelPriors(
                beta_mu, beta_sigma, theta_cov=beta_cov, **dispersion
            )

            def chain(chain_id, seed, progress_manager=None, chain_id_kw=None):
                rng = np.random.default_rng(seed)
                return run_chain(
                    self._y,
                    X,
                    SARFilter(
                        self._W_sparse,
                        1,
                        lower,
                        upper,
                        krylov_degree=krylov_degree,
                        krylov_dmax=krylov_dmax,
                    ),
                    CountPanelFE(),
                    priors,
                    draws,
                    tune,
                    thin=thin,
                    rng=rng,
                    chain_id=chain_id if chain_id_kw is None else chain_id_kw,
                    progress_manager=progress_manager,
                    store_log_lik=log_likelihood,
                    offset=self._offset,
                    start=profile.draw(rng, init_jitter),
                )

            results = run_chains(
                chain_fn=chain,
                n_chains=chains,
                seeds=seeds,
                n_jobs=n_jobs,
                progressbar=progressbar,
                parallel=(n_jobs != 1),
                draws=draws,
                tune=tune,
                model_type="sar_negbin",
                timeout=timeout,
            )

        def stacked(name):
            return np.stack([r[name] for r in results])

        posterior = {name: stacked(name) for name in ("rho", "beta", "alpha")}
        self._warn_pg_information(
            [r["pg_information_ratio"] for r in results], posterior["alpha"]
        )
        self._idata = gibbs_to_inference_data(
            posterior_samples=posterior,
            log_likelihood={"obs": stacked("log_lik")} if log_likelihood else None,
            observed_data={"obs": self._y_int},
            coords={
                "coefficient": list(self._feature_names),
                "obs_id": list(range(n)),
            },
            dims={"beta": ["coefficient"], "obs": ["obs_id"]},
        )
        return self._idata

    def _warn_pg_information(self, ratios, alpha_draws) -> None:
        """Warn when the PG augmentation over-states the data (see the sampler)."""
        warn_pg_information(
            ratios, float(np.median(alpha_draws[:, 0])), float(np.mean(self._y))
        )

    # ------------------------------------------------------------------
    # Posterior-mean fitted values
    # ------------------------------------------------------------------
    def _fitted_mean_from_posterior_static(self) -> np.ndarray:
        r"""Posterior-mean fitted expected counts.

        Computes :math:`\exp(\eta)` where
        :math:`\eta = (I - \rho W)^{-1} X\beta` at the posterior means of
        :math:`\rho` and :math:`\beta`.  There is no :math:`\sigma z`
        term because the reduced form has no latent random effect.
        """
        rho = float(self._posterior_mean("rho"))
        beta = self._posterior_mean("beta")
        n = self._X.shape[0]
        eta = CachedSparseSolver([self._W_sparse], n).solve([-rho], self._X @ beta)
        return np.exp(self._with_offset(eta))

    # ------------------------------------------------------------------
    # Impacts (log-mean and count scales)
    # ------------------------------------------------------------------

    def _compute_impacts_posterior_static(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute posterior impacts on the log-mean scale for each draw."""
        from ...diagnostics.lmtests import _get_posterior_draws

        idata = self.inference_data
        rho_draws = _get_posterior_draws(idata, "rho")
        beta_draws = _get_posterior_draws(idata, "beta")

        mean_diag = self._batch_mean_diag(rho_draws)
        mean_row_sum = self._batch_mean_row_sum(rho_draws)

        ni = self._nonintercept_indices
        direct_samples = mean_diag[:, None] * beta_draws[:, ni]
        total_samples = mean_row_sum[:, None] * beta_draws[:, ni]
        indirect_samples = total_samples - direct_samples

        return direct_samples, indirect_samples, total_samples

    def _compute_count_scale_impacts_posterior(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Compute posterior impacts on the expected-count scale for each draw.

        Notes
        -----
        For the SAR-NB model with

        .. math::

            \mu = \exp\{(I - \rho W)^{-1} X\beta\},

        the average partial-effect matrix for covariate :math:`x_r` on the
        response scale is

        .. math::

            \frac{\partial \mu}{\partial x_r'} =
            \operatorname{diag}(\mu) (I - \rho W)^{-1} \beta_r.

        Direct, indirect, and total effects are the average diagonal, the
        average off-diagonal sum, and their sum respectively.

        :math:`(I - \rho W)^{-1}X`, the multiplier's diagonal and its row sums
        are all functions of the scalar :math:`\rho`, computed exactly at a few
        values and interpolated across the draws
        (:class:`~neighbayes.samplers._utils._sparse_solve.ResolventInterpolant`),
        so no draw factors anything.
        """
        from ...diagnostics.lmtests import _get_posterior_draws
        from ...samplers._utils._sparse_solve import ResolventInterpolant

        idata = self.inference_data
        rho = _get_posterior_draws(idata, "rho")
        beta = _get_posterior_draws(idata, "beta")
        ni = self._nonintercept_indices
        F = ResolventInterpolant(
            self._W_sparse, rho, rhs=self._X, diag=True, row_sums=True
        )
        L = F.weights(rho)
        SX, diag, rows = F.values["rhs"], F.values["diag"], F.values["row_sums"]

        direct = np.empty((rho.size, len(ni)), dtype=np.float64)
        total = np.empty((rho.size, len(ni)), dtype=np.float64)
        for g in range(rho.size):
            eta = self._with_offset(L[g] @ (SX @ beta[g]))
            mu = np.exp(np.clip(eta, -50.0, 50.0))
            direct[g] = np.mean(mu * (L[g] @ diag)) * beta[g, ni]
            total[g] = np.mean(mu * (L[g] @ rows)) * beta[g, ni]
        return direct, total - direct, total

    def impacts(
        self,
        return_posterior_samples: bool = False,
        scale: str = "logmean",
    ):
        r"""Compute Bayesian inference for direct, indirect, and total impacts.

        Parameters
        ----------
        return_posterior_samples : bool, optional
            If ``True``, also return the posterior draws for each effect type.
        scale : {"logmean", "count"}, default "logmean"
            Scale on which impacts are reported.

            ``"logmean"`` returns the current default impacts on the linear
            predictor scale :math:`\log \mu`.

            ``"count"`` returns impacts on the expected-count scale
            :math:`\mu = \exp(\eta)`, which also needs the diagonal of the
            spatial multiplier at each posterior draw.
        """
        if scale == "logmean":
            return super().impacts(return_posterior_samples=return_posterior_samples)
        if scale != "count":
            raise ValueError("scale must be either 'logmean' or 'count'.")
        if self._design == "latent":
            return self._latent_impacts(scale, return_posterior_samples)
        if self._design != "static":
            raise NotImplementedError(
                "Count-scale impacts are implemented for the cross-section only."
            )

        self._require_fit()
        return self._effects_frame(
            *self._compute_count_scale_impacts_posterior(),
            return_posterior_samples=return_posterior_samples,
            scale=scale,
        )
