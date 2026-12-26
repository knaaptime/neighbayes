r"""The reduced-form SAR logit and probit.

Shared by :class:`~neighbayes.models.SARLogit` and
``SARProbit(latent=False)``:

.. math::

    y_i \sim \mathrm{Bernoulli}(F(\eta_i)), \qquad
    \eta = (I - \rho W)^{-1} X\beta,

with :math:`F` the logistic or normal distribution function.  The spatial lag
enters the linear predictor as a deterministic mean-propagator, so the
``|I − ρW|`` Jacobian cancels when β is marginalized out.  The sampler is
:mod:`neighbayes.samplers.binary_reduced`: Pólya–Gamma (logit) or Albert–Chib
(probit) augmentation, conjugate β, and a β-collapsed slice on ρ.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import expit, ndtr

from ..._lazy_deps import xr
from ..._sparse_lu import CachedSparseSolver
from ...samplers._utils._idata import gibbs_to_inference_data
from ...samplers._utils._profile_start import ProfileStart, intercept_column
from ...samplers.binary_reduced import run_chain, run_chains_jax_reduced_binary
from ...samplers.count_panel._filters import SARFilter
from ...samplers.gaussian._chain_runner import run_chains
from ...samplers.negbin_reduced._core import (
    _KRYLOV_DEGREE_DEFAULT,
    _KRYLOV_DMAX_DEFAULT,
)
from ..priors import BinaryGibbsPriors


def _inverse_link(link: str, eta: np.ndarray) -> np.ndarray:
    """``P(y = 1)`` at the linear predictor ``eta``."""
    return expit(eta) if link == "logit" else ndtr(eta)


def _link_density(link: str, eta: np.ndarray) -> np.ndarray:
    """``F'(eta)``: the inverse link's derivative."""
    if link == "logit":
        p = expit(eta)
        return p * (1.0 - p)
    return np.exp(-0.5 * eta * eta) / np.sqrt(2.0 * np.pi)


class ReducedBinaryMixin:
    """The reduced-form SAR binary model's Gibbs fit, fitted values and impacts.

    The host sets ``_link`` and ``_index_scale``; the latent design, where the
    class has one, dispatches to :class:`._latent.LatentMixin`.
    """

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
    ) -> xr.DataTree:
        r"""Sample the reduced-form posterior by block Gibbs (Pólya–Gamma or Albert–Chib).

        Parameters
        ----------
        draws, tune, chains : int
            Post-warmup draws, warmup draws, and number of chains.
        random_seed : int or None
            Seed for reproducibility.
        thin : int
            Keep every ``thin``-th draw. Default 1 (no thinning).
        n_jobs : int
            Number of parallel chains (NumPy path). -1 = all CPUs.
        progressbar : bool
            Show per-chain progress bars.
        backend : {"numpy", "jax"}
            Execution backend.  ``"jax"`` (the default via ``"auto"``) runs
            the chains in parallel threads, one compiled program each; ``"numpy"``
            runs the panels' shared equation on one period.
        init_jitter : float, default 0.1
            Std-dev of the Gaussian jitter applied to the profile-loglik
            initial state.
        slice_width : float, default 0.4
            Stepping-out width for the ρ slice sampler (JAX path).
        krylov_degree : int
            Krylov basis degree for the shift-invert polynomial
            approximation of :math:`(I - \rho W)^{-1} X` inside the ρ-slice
            density.  Used by both backends.
        krylov_dmax : float
            Maximum :math:`|\Delta\rho|` for which the Krylov basis is used.
        timeout : float or None, default None
            Maximum wall-clock seconds for the NumPy parallel chains.

        Returns
        -------
        xr.DataTree
            With posterior (``rho``, ``beta``), log_likelihood, and
            observed_data groups.
        """
        y = np.asarray(self._y, dtype=np.float64)
        X = np.ascontiguousarray(self._X, dtype=np.float64)
        link = self._link
        bounds = self._logdet_bounds
        lower, upper = float(bounds.rho_min), float(bounds.rho_max)
        # Link-scale Gelman et al. (2008) default unless overridden.
        beta_mu, beta_cov = self._resolved_beta_cov(link=link)
        priors = BinaryGibbsPriors(
            beta_mu=beta_mu,
            beta_sigma=np.sqrt(np.diag(beta_cov)),
            beta_cov=beta_cov,
            rho_lower=lower,
            rho_upper=upper,
        )
        profile = ProfileStart(y, X, self._W_sparse, lower, upper)
        seeds = np.random.default_rng(random_seed).integers(0, 2**31, size=chains)
        seeds = [int(s) for s in seeds]

        if backend == "jax":
            results = run_chains_jax_reduced_binary(
                y=y,
                X=X,
                W_sparse=self._W_sparse,
                priors=priors,
                inits=[
                    profile.draw(np.random.default_rng(s), init_jitter) for s in seeds
                ],
                draws=draws,
                tune=tune,
                thin=thin,
                intercept_col=intercept_column(X),
                krylov_degree=krylov_degree,
                krylov_dmax=krylov_dmax,
                slice_width=slice_width,
                jax_seeds=seeds,
                progressbar=progressbar,
                krylov_reuse=krylov_reuse,
                store_log_lik=log_likelihood,
                link=link,
            )
        else:

            def chain(chain_id, seed, progress_manager=None, chain_id_kw=None):
                rng = np.random.default_rng(seed)
                return run_chain(
                    y,
                    X,
                    SARFilter(
                        self._W_sparse,
                        1,
                        lower,
                        upper,
                        krylov_degree=krylov_degree,
                        krylov_dmax=krylov_dmax,
                    ),
                    priors,
                    profile.draw(rng, init_jitter),
                    draws,
                    tune,
                    link=link,
                    thin=thin,
                    rng=rng,
                    chain_id=chain_id if chain_id_kw is None else chain_id_kw,
                    progress_manager=progress_manager,
                    store_log_lik=log_likelihood,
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
                model_type=self._model_type,
                timeout=timeout,
            )

        def stacked(name):
            return np.stack([r[name] for r in results])

        self._idata = gibbs_to_inference_data(
            posterior_samples={"rho": stacked("rho"), "beta": stacked("beta")},
            log_likelihood={"obs": stacked("log_lik")} if log_likelihood else None,
            observed_data={"obs": y},
            coords={"coefficient": list(self._feature_names)},
            dims={"beta": ["coefficient"]},
        )
        return self._idata

    def _build_pymc_model_static(self):
        """Not supported — the reduced form uses a Gibbs sampler, not NUTS."""
        raise NotImplementedError(
            f"{type(self).__name__} does not build a PyMC model. "
            "Use the fit() method for Gibbs sampling."
        )

    def _fitted_probabilities_static(self) -> np.ndarray:
        """Compute fitted probabilities at posterior mean parameters.

        Returns the probability P(y=1) = F(η), with F the link's inverse,
        where η is computed from the posterior mean of ρ and β via the reduced
        form: η = (I - ρW)⁻¹ Xβ.

        Returns
        -------
        probs : ndarray of shape (n,)
            Fitted probabilities at posterior mean.
        """
        self._require_fit()
        rho = float(self._posterior_mean("rho"))
        beta = self._posterior_mean("beta")
        solver = CachedSparseSolver([self._W_sparse], self._X.shape[0])
        return _inverse_link(self._link, solver.solve([-rho], self._X @ beta))

    def _fitted_mean_from_posterior_static(self) -> np.ndarray:
        """Compute fitted values at posterior mean parameters.

        For a binary model, the fitted mean is the fitted probability.
        """
        return self._fitted_probabilities_static()

    def _compute_impacts_posterior(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute posterior impacts on the latent index (link) scale for each draw."""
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

    #: Threshold above which probability-scale impacts use the
    #: sparse Hutchinson path instead of the eigendecomposition path.
    _PROBABILITY_EFFECTS_EIGEN_MAX_N: int = 2000

    def _compute_probability_scale_impacts_posterior(
        self,
        method: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Compute posterior impacts on the probability scale for each draw.

        Notes
        -----
        For the reduced-form SAR with

        .. math::

            \eta = (I - \rho W)^{-1} X\beta, \qquad p = F(\eta),

        the average partial-effect matrix for covariate :math:`x_r` on the
        response (probability) scale is

        .. math::

            \frac{\partial p}{\partial x_r'} =
            \operatorname{diag}\bigl(F'(\eta)\bigr)
            (I - \rho W)^{-1} \beta_r,

        with :math:`F'(\eta) = p(1 - p)` for the logit (LeSage & Pace 2009;
        §3.6 of the spatial PG paper) and :math:`\phi(\eta)` for the probit.
        Direct, indirect, and total effects are the average diagonal, the
        average row sum minus diagonal, and the average row sum of this
        matrix respectively.

        For ``n ≤ _PROBABILITY_EFFECTS_EIGEN_MAX_N`` (default 2000) this
        uses the shared eigendecomposition cache; otherwise it falls back
        to per-draw sparse LU + Hutchinson diagonal estimation.
        """
        from ...diagnostics.lmtests import _get_posterior_draws

        idata = self.inference_data
        rho_draws = _get_posterior_draws(idata, "rho")
        beta_draws = _get_posterior_draws(idata, "beta")

        n = self._X.shape[0]
        ni = self._nonintercept_indices
        n_draws = rho_draws.shape[0]
        n_effects = len(ni)

        if method not in {"auto", "eigen", "sparse"}:
            raise ValueError(
                f"method must be one of {{'auto', 'eigen', 'sparse'}}, got {method!r}."
            )

        use_sparse = method == "sparse" or (
            method == "auto" and n > self._PROBABILITY_EFFECTS_EIGEN_MAX_N
        )
        if use_sparse:
            return self._compute_probability_scale_impacts_posterior_sparse(
                rho_draws=rho_draws,
                beta_draws=beta_draws,
                n=n,
                ni=ni,
                n_draws=n_draws,
                n_effects=n_effects,
            )

        direct_samples = np.empty((n_draws, n_effects), dtype=np.float64)
        total_samples = np.empty((n_draws, n_effects), dtype=np.float64)

        decomp = self._W_eigendecomposition
        if decomp is None:
            raise ValueError("No spatial weights matrix available.")
        eigs_c = decomp[0]
        V_c = decomp[1]
        Vinv_c = decomp[2]

        VinvX = Vinv_c @ self._X.astype(np.complex128)
        ones_c = np.ones(n, dtype=np.complex128)
        Vinv_ones = Vinv_c @ ones_c

        for draw_idx, (rho, beta) in enumerate(
            zip(rho_draws, beta_draws, strict=False)
        ):
            inv_eigs_c = 1.0 / (1.0 - float(rho) * eigs_c)

            coeff = inv_eigs_c * (VinvX @ beta.astype(np.complex128))
            eta = (V_c @ coeff).real.astype(np.float64)
            w = _link_density(self._link, eta)

            multiplier_diag = ((V_c * Vinv_c.T) @ inv_eigs_c).real.astype(np.float64)
            if self._is_row_std:
                multiplier_row_sums = self._multiplier_row_sums(rho)
            else:
                multiplier_row_sums = (V_c @ (inv_eigs_c * Vinv_ones)).real.astype(
                    np.float64
                )

            direct_base = float(np.mean(w * multiplier_diag))
            total_base = float(np.mean(w * multiplier_row_sums))

            direct_samples[draw_idx] = direct_base * beta[ni]
            total_samples[draw_idx] = total_base * beta[ni]

        indirect_samples = total_samples - direct_samples
        return direct_samples, indirect_samples, total_samples

    def _compute_probability_scale_impacts_posterior_sparse(
        self,
        rho_draws: np.ndarray,
        beta_draws: np.ndarray,
        n: int,
        ni: list[int],
        n_draws: int,
        n_effects: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Probability-scale impacts via sparse solves + Hutchinson.

        One LU per draw, with the link's density :math:`F'(\eta)` weighting the
        multiplier's Hutchinson diagonal and its row sums.
        """

        solver = CachedSparseSolver([self._W_sparse], n)
        ones = np.ones(n, dtype=np.float64)
        rng = np.random.default_rng(42)
        n_probes = 20

        Z = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64),
            size=(n, n_probes),
        )

        direct_samples = np.empty((n_draws, n_effects), dtype=np.float64)
        total_samples = np.empty((n_draws, n_effects), dtype=np.float64)

        for draw_idx, (rho, beta) in enumerate(
            zip(rho_draws, beta_draws, strict=False)
        ):
            rho_f = float(rho)
            Xbeta = self._X @ beta
            if self._is_row_std:
                rhs = np.empty((n, 1 + n_probes), dtype=np.float64)
                rhs[:, 0] = Xbeta
                rhs[:, 1:] = Z
                sol = solver.solve([-rho_f], rhs)
                eta = sol[:, 0]
                AinvZ = sol[:, 1:]
                multiplier_row_sums = self._multiplier_row_sums(rho_f)
            else:
                rhs = np.empty((n, 2 + n_probes), dtype=np.float64)
                rhs[:, 0] = Xbeta
                rhs[:, 1] = ones
                rhs[:, 2:] = Z
                sol = solver.solve([-rho_f], rhs)
                eta = sol[:, 0]
                multiplier_row_sums = sol[:, 1]
                AinvZ = sol[:, 2:]

            w = _link_density(self._link, eta)

            multiplier_diag = np.mean(Z * AinvZ, axis=1)

            direct_base = float(np.mean(w * multiplier_diag))
            total_base = float(np.mean(w * multiplier_row_sums))

            direct_samples[draw_idx] = direct_base * beta[ni]
            total_samples[draw_idx] = total_base * beta[ni]

        indirect_samples = total_samples - direct_samples
        return direct_samples, indirect_samples, total_samples

    def _sar_binary_impacts(
        self, scale: str, return_posterior_samples: bool, method: str
    ):
        """Impacts on the latent index (``_index_scale``) or the probability scale.

        The latent design's probability-scale impacts integrate over the
        propagated disturbances (:meth:`._latent.LatentMixin._latent_impacts`).
        """
        if scale == self._index_scale or self._design == "latent":
            return self._latent_impacts(scale, return_posterior_samples)
        if scale != "probability":
            raise ValueError(
                f"scale must be either {self._index_scale!r} or 'probability'."
            )
        self._require_fit()
        return self._effects_frame(
            *self._compute_probability_scale_impacts_posterior(method=method),
            return_posterior_samples=return_posterior_samples,
            scale=scale,
        )
