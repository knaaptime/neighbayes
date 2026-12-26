r"""Zero-inflated SAR negative binomial: the latent model, or the reduced form.

The unmarked ``SARZINB`` is the latent model (ADR 0004): each part a latent
SAR propagating its own disturbance, a unit active when its logistic utility
is positive and its count then Poisson given the log-mean
(:mod:`._latent_two_part`).  ``latent=False`` is the reduced form, which
composes a reduced-form SAR logit zero part with a reduced-form SAR NB count
part via a zero-allocation block:

.. math::

    d_i \mid \eta_{z,i} &\sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\eta_{z,i})) \\
    \eta_z &= (I - \rho_z W_z)^{-1} X_z\beta_z \\
    y_i \mid d_i, \eta_i^{\mathrm{cnt}}, \alpha &\sim \begin{cases}
        0 & \text{if } d_i = 0 \\
        \mathrm{NegBin}(\exp(\eta_i^{\mathrm{cnt}}), \alpha) & \text{if } d_i = 1
    \end{cases} \\
    \eta^{\mathrm{cnt}} &= (I - \rho W_{\mathrm{cnt}})^{-1} X\beta

In the reduced form both parts' spatial lags enter the linear predictors as
deterministic mean propagators (no random effects), so the
``|I − ρ_z W_z|`` / ``|I − ρW|`` Jacobians cancel under marginalization.  The
Pólya–Gamma augmentation yields fully conjugate Gibbs updates for all blocks
except ρ, ρ_z and α, which use 1-D adaptive slice sampling.  The NumPy and JAX
backends fit the same model block-for-block.  ``ρ_z``, ``β_z`` are the
posterior's ``rho_zero``, ``beta_zero``.

Use this model when:
- The response is a non-negative integer count with excess zeros.
- You need spatial autocorrelation in both the zero part (activation) and the
  count part (intensity).
- The two processes may operate on different spatial scales
  (different W matrices).

References
----------
Lambert, D. (1992). Zero-inflated Poisson regression, with an
application to defects in manufacturing. *Technometrics* 34(1), 1–14.

Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference
for logistic models using Pólya–Gamma latent variables.
*JASA* 108(504), 1339–1349.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from ..._lazy_deps import xr
from ..._sparse_lu import CachedSparseSolver
from ...samplers._utils._idata import gibbs_to_inference_data
from ...samplers._utils._profile_start import ProfileStart
from ...samplers.count_panel._core import CountPanelFE
from ...samplers.count_panel._filters import SARFilter
from ...samplers.gaussian._chain_runner import run_chains
from ...samplers.zinb import ZINBGibbsPriors  # registers the Gibbs entry
from ...samplers.zinb._generic import ZINBPriors, run_chain
from .._base._nb import nb_alpha_fixed, nb_alpha_rv
from .._mixins._designs import CountDesigns
from .._mixins._zero_part import ZeroPartMixin
from .._mixins._zinb import ZINBMixin
from ..base import SpatialModel
from ..panel._zinb import _ZINBPanel
from ..priors import PanelZINBPriors, SARZINBPriors
from ._latent_two_part import LatentZINBMixin


class SARZINB(
    CountDesigns, _ZINBPanel, ZeroPartMixin, LatentZINBMixin, ZINBMixin, SpatialModel
):
    """Bayesian zero-inflated SAR negative binomial: latent, or reduced with ``latent=False``.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula for the **count** equation, e.g.
        ``"y ~ x1 + x2"``. Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Non-negative integer counts of shape ``(n,)``. Required in
        matrix mode.
    X : array-like, optional
        Count covariate matrix of shape ``(n, k)``. Required in matrix
        mode.
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part covariate matrix of shape ``(n, p)``; a DataFrame's column
        names label ``beta_zero``. If ``None`` (and no ``formula_zero``),
        defaults to ``X`` (the same covariates in both parts).
    formula_zero : str, optional
        Right-hand side for the **zero** part, e.g. ``"~ z1 + z2"``,
        evaluated on ``data`` (formula mode). Alternative to ``X_zero``.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights for the **count** part, shape ``(n, n)`` (``N × N``
        in a panel).
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        Spatial weights for the **zero** part. If ``None``, uses ``W`` (the
        same weights in both parts).
    priors : dict, optional
        Override default priors. Supported keys:

        - ``beta_mu_zero``, ``beta_sigma_zero`` (float or array, default
          Gelman et al. 2008 on the logit scale, centered at even odds): Normal
          prior on ``beta_zero``.
        - ``rho_lower_zero``, ``rho_upper_zero`` (float, default -0.999 and
          0.999): bounds for ``rho_zero``.
        - ``beta_mu``, ``beta_sigma`` (float or array, default Gelman et al.
          2008 on the log scale, :func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): Normal prior on β, inputs centered,
          the centered intercept at scale 10, a numeric slope at
          ``2.5 / (2 sd(x_j))``.
        - ``rho_lower`` (float, default -0.999): Lower bound for ρ.
        - ``rho_upper`` (float, default 0.999): Upper bound for ρ.
        - ``alpha_sigma``, ``alpha_nu`` (float, default 2.5 and 3.0):
          Half-Student-t(ν, σ) prior on the NB dispersion α.
        - ``alpha_fixed`` (float, optional): hold α at this value instead;
          a large value (10-20 times the typical mean count) makes the count
          part essentially Poisson on the same exact sampler.

        See :class:`~neighbayes.models.priors.SARZINBPriors`.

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
        time, the model is a panel (:mod:`neighbayes.models.panel._zinb`),
        stacked by period, then unit, with structural zeros per period;
        ``X_zero`` may vary over time.  A panel's priors are
        :class:`~neighbayes.models.priors.PanelZINBPriors`.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods.
    unit_effects : {None, "random"}, default None
        A panel's random unit effects, inside the count filter.  The zero
        part has none: a unit effect there would compete with the zero
        process for the same information.
    time_effects : bool, default False
        A panel's fixed time effects in the count part (add period dummies to
        ``X_zero`` for period effects in the zero part).
    mundlak : bool, default False
        Add the unit means of the time-varying columns to a panel's count
        design.  Needs unit effects.
    latent : bool, default True
        The latent model; ``False`` fits the reduced form.  In the latent
        model each part is a latent SAR propagating its own disturbance, a
        unit active when its logistic utility is positive and its count then
        Poisson given the log-mean
        (:mod:`neighbayes.samplers.two_part_latent`).  As a panel its count
        part takes the effects above inside its filter, its zero part none.

    Notes
    -----
    ``fit()`` defaults to a 9-block Gibbs sampler that composes the SAR-logit
    blocks of the zero part (ω_z, η_z, β_z, ρ_z), the zero-allocation block (z), and the
    reduced-form SAR-NB blocks (ω^cnt, β, ρ, α); ``sampler="nuts"`` fits the
    same model and priors in PyMC (``ZeroInflatedNegativeBinomial``).

    ``activation_probabilities``, ``zero_attribution`` and the fitted means are
    posterior expectations averaged over draws; ``posterior_predictive``
    simulates ``d ~ Bern(π)``, ``y = d · NB``.
    """

    _DESIGNS = {
        "static": {},
        "latent": {"_gibbs_key": ("zinb_latent", "cross_section")},
        "panel": {"_priors_cls": PanelZINBPriors, "_gibbs_key": ("zinb", "panel")},
    }
    _zero_part = True
    _latent_panel = True
    _latent_default = True

    _spatial_params: tuple[str, ...] = ("rho", "rho_zero")
    _model_type: str = "zinb_sar"
    _gibbs_key: tuple[str, str] | None = ("zinb", "cross_section")
    _priors_cls = SARZINBPriors

    def _init_static(self) -> None:
        # Binary activity indicator: d = 1(y > 0)
        self._d = (self._y > 0).astype(np.float64)

    def _profile_starts(self, priors: ZINBGibbsPriors) -> tuple[ProfileStart, ...]:
        """Where the selection and the count start: the activity indicator, and the
        logs of the positive counts (some zeros are structural), on their designs."""
        sel = ProfileStart(
            self._d, self._Z, self._W_zero_sparse, priors.lam_lower, priors.lam_upper
        )
        log_y = np.log(self._y + 0.5) - (0.0 if self._offset is None else self._offset)
        rows = self._y > 0
        if rows.sum() <= self._X.shape[1]:
            rows = np.ones_like(rows)
        cnt = ProfileStart(
            log_y[rows],
            self._X,
            self._W_sparse,
            priors.rho_lower,
            priors.rho_upper,
            rows=rows,
        )
        return sel, cnt

    def _zinb_priors(self) -> ZINBGibbsPriors:
        """Resolved priors, shared by the Gibbs and NUTS paths.

        Gelman et al. (2008) defaults on each equation's link scale: log for
        the count equation; logit for the latent selection, centered at even
        odds because the structural zeros are not observed.
        """
        bounds = self._logdet_bounds
        rho_lower, rho_upper = float(bounds.rho_min), float(bounds.rho_max)
        beta_mu, beta_cov = self._resolved_beta_cov(link="log")
        g_mu, g_cov = self._resolved_beta_cov(
            self._Z,
            self._sel_feature_names,
            link="logit",
            y=np.full(self._Z.shape[0], 0.5),
            mu_key="beta_mu_zero",
            sigma_key="beta_sigma_zero",
        )
        return ZINBGibbsPriors(
            gamma_mu=g_mu,
            gamma_sigma=np.sqrt(np.diag(g_cov)),
            gamma_cov=g_cov,
            lam_lower=float(self.priors.get("rho_lower_zero", rho_lower)),
            lam_upper=float(self.priors.get("rho_upper_zero", rho_upper)),
            beta_mu=beta_mu,
            beta_sigma=np.sqrt(np.diag(beta_cov)),
            beta_cov=beta_cov,
            rho_lower=float(self.priors.get("rho_lower", rho_lower)),
            rho_upper=float(self.priors.get("rho_upper", rho_upper)),
            alpha_sigma=float(self.priors.get("alpha_sigma", 2.5)),
            alpha_nu=float(self.priors.get("alpha_nu", 3.0)),
            alpha_fixed=nb_alpha_fixed(self.priors),
        )

    def _fit_gibbs_static(
        self,
        *,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        thin: int = 1,
        n_jobs: int = 1,
        progressbar: bool = True,
        backend: str = "numpy",
        timeout: float | None = None,
        log_likelihood: bool = False,
    ) -> xr.DataTree:
        """Sample posterior via 9-block Pólya–Gamma Gibbs.

        Parameters
        ----------
        draws, tune, chains : int
            Post-warmup draws, warmup draws, and number of chains.
        random_seed : int, optional
            Seed for reproducibility.
        thin : int
            Keep every ``thin``-th draw. Default 1.
        n_jobs : int
            Number of parallel chains. 1 = sequential.
        progressbar : bool
            Show per-chain progress bars.
        backend : {"numpy", "jax"}
            Execution backend — both fit the *same* reduced-form ZINB (a
            reduced SAR logit zero part and a reduced SAR NB count part).  ``"jax"``
            (the default via ``"auto"``) runs the chains in parallel threads;
            ``"numpy"`` runs the panels' kernel
            (:mod:`~neighbayes.samplers.zinb._generic`) on one period.
        timeout : float or None
            Maximum wall-clock seconds for parallel chains.

        Returns
        -------
        xarray.DataTree
            Posterior draws of ``rho_zero``, ``beta_zero``, ``rho``, ``beta``,
            ``alpha`` and pointwise ``log_likelihood``.
        """
        n = self._X.shape[0]

        if n < 900:
            warnings.warn(
                f"Zero-inflated NB models require large samples for "
                f"reliable spatial parameter recovery. With n={n}, "
                f"posterior estimates of rho, rho_zero and alpha may be severely "
                f"attenuated. n ≥ 900 is recommended.",
                UserWarning,
                stacklevel=2,
            )

        priors = self._zinb_priors()
        profiles = self._profile_starts(priors)
        seeds = np.random.default_rng(random_seed).integers(0, 2**31, size=chains)
        seeds = [int(s) for s in seeds]

        if backend == "jax":
            from ...samplers.zinb._jax import run_chains_jax_zinb

            inits = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                inits.append(tuple(profile.draw(rng) for profile in profiles))
            results = run_chains_jax_zinb(
                y=self._y,
                Z=self._Z,
                X=self._X,
                W_zero_sparse=self._W_zero_sparse,
                W_cnt_sparse=self._W_sparse,
                priors=priors,
                inits=inits,
                draws=draws,
                tune=tune,
                thin=thin,
                jax_seeds=seeds,
                progressbar=progressbar,
                store_log_lik=log_likelihood,
                offset=self._offset,
            )
        else:
            kernel_priors = ZINBPriors(
                gamma_mu=priors.gamma_mu,
                gamma_sigma=priors.gamma_sigma,
                gamma_cov=priors.gamma_cov,
                theta_mu=priors.beta_mu,
                theta_sigma=priors.beta_sigma,
                theta_cov=priors.beta_cov,
                alpha_sigma=priors.alpha_sigma,
                alpha_nu=priors.alpha_nu,
                alpha_fixed=priors.alpha_fixed,
            )

            def chain(chain_id, seed, progress_manager=None, chain_id_kw=None):
                rng = np.random.default_rng(seed)
                return run_chain(
                    self._y,
                    self._X,
                    self._Z,
                    SARFilter(self._W_sparse, 1, priors.rho_lower, priors.rho_upper),
                    SARFilter(
                        self._W_zero_sparse, 1, priors.lam_lower, priors.lam_upper
                    ),
                    CountPanelFE(),
                    kernel_priors,
                    draws,
                    tune,
                    thin=thin,
                    rng=rng,
                    chain_id=chain_id if chain_id_kw is None else chain_id_kw,
                    progress_manager=progress_manager,
                    store_log_lik=log_likelihood,
                    offset=self._offset,
                    start=tuple(profile.draw(rng) for profile in profiles),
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
                model_type="zinb_sar",
                timeout=timeout,
            )

        def stacked(name):
            return np.stack([r[name] for r in results])

        self._idata = gibbs_to_inference_data(
            posterior_samples={
                name: stacked(name)
                for name in ("rho_zero", "beta_zero", "rho", "beta", "alpha")
            },
            log_likelihood={"obs": stacked("log_lik")} if log_likelihood else None,
            observed_data={"obs": self._y_int},
            coords={
                "coefficient_zero": list(self._sel_feature_names),
                "coefficient": list(self._feature_names),
                "obs_id": list(range(n)),
            },
            dims={
                "beta_zero": ["coefficient_zero"],
                "beta": ["coefficient"],
                "obs": ["obs_id"],
            },
        )
        return self._idata

    def _build_pymc_model_static(self):
        r"""Reduced-form ZINB for NUTS: the same model and priors as the Gibbs path.

        ``y ~ ZINB(ψ = π, μ = exp(η_cnt), α)`` with
        ``η_z = (I − ρ_z W_z)⁻¹X_zβ_z`` and ``η_cnt = (I − ρW)⁻¹Xβ``; PyMC's ``ψ`` is
        the probability of the NB component, i.e. the activation probability π.
        No ``log|I − ρW|`` terms: neither ``y`` nor ``d`` is transformed.
        """
        import pytensor.tensor as pt

        from ..._lazy_deps import pm
        from ..._ops import SparseSARSolveOp
        from .._base._shared import beta_prior_rv

        pv = self._zinb_priors()
        with pm.Model(coords=self._model_coords(self._zinb_coords())) as model:
            lam = pm.Uniform("rho_zero", lower=pv.lam_lower, upper=pv.lam_upper)
            gamma = beta_prior_rv(
                "beta_zero", pv.gamma_mu, pv.gamma_cov, dims="coefficient_zero"
            )
            rho = pm.Uniform("rho", lower=pv.rho_lower, upper=pv.rho_upper)
            beta = beta_prior_rv("beta", pv.beta_mu, pv.beta_cov, dims="coefficient")
            alpha = nb_alpha_rv(pv.alpha_fixed, pv.alpha_nu, pv.alpha_sigma)
            eta_sel = SparseSARSolveOp(self._W_zero_sparse)(
                lam, pt.dot(pt.as_tensor_variable(self._Z), gamma)
            )
            eta_cnt = self._with_offset(
                SparseSARSolveOp(self._W_sparse)(
                    rho, pt.dot(pt.as_tensor_variable(self._X), beta)
                )
            )
            pm.ZeroInflatedNegativeBinomial(
                "obs",
                psi=pm.math.sigmoid(eta_sel),
                mu=pt.exp(eta_cnt),
                alpha=alpha,
                observed=self._y_int,
            )
        return model

    def _zinb_coords(self) -> dict:
        return {"coefficient_zero": list(self._sel_feature_names)}

    def _part_etas_static(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """``(η_sel, η_cnt)`` at posterior draw ``g``."""
        n = self._X.shape[0]
        lam = float(self._flat_draw("rho_zero")[g])
        rho = float(self._flat_draw("rho")[g])
        gamma = self._flat_draw("beta_zero")[g]
        beta = self._flat_draw("beta")[g]
        eta_sel = CachedSparseSolver([self._W_zero_sparse], n).solve(
            [-lam], self._Z @ gamma
        )
        eta_cnt = CachedSparseSolver([self._W_sparse], n).solve([-rho], self._X @ beta)
        return eta_sel, self._with_offset(eta_cnt)
