"""The Gibbs sampler of the Gaussian spatial models, from data to a DataTree.

:class:`GaussianGibbs` runs the chains on NumPy (:class:`._core.GaussianChain`)
or on JAX (:mod:`._jax`), both slice-sampling ρ/λ with β integrated out, adapts
the log-determinant halfway through warmup, and assembles the draws.
"""

from __future__ import annotations

import logging
import time
from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor

from ..._lazy_deps import xr
from ..._logdet import Logdet, jax_evaluator
from ..._logdet._probe_check import WarmupProbes
from ..._logdet._warmup import WarmupJacobian
from .._utils._idata import gibbs_to_inference_data
from .._utils._seeds import jax_chain_seeds, spawn_chain_seeds
from .._utils._sweeps import logdet_sweep_midpoint, run_sweep_chains
from ._core import GaussianChain, GaussianGibbsCache, GaussianGibbsPriors, initialize

_log = logging.getLogger(__name__)


def _chain_rho(chain) -> float:
    return chain.state.rho


class GaussianGibbs:
    """The partially collapsed Gibbs sampler (β, σ², ρ/λ) for one model's data.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Response vector.
    X : ndarray of shape (n, k)
        Design matrix (for SDM/SDEM, this is [X, WX]).
    W_sparse : csr_matrix of shape (n, n)
        Row-standardized spatial weights matrix.
    priors : GaussianGibbsPriors
        Prior hyperparameters.
    logdet : Logdet or None
        The Jacobian's ``log|I - ρW|``, counted over a panel's periods;
        ``None`` when the sampler fits its own in warmup.
    feature_names : list of str
        Names for the columns of X (for DataTree coords).
    model_type : str
        One of "sar", "sem", "sdm", "sdem".
    Wy : ndarray of shape (n,) or None
        W @ y, when the model holds it already.
    nu : float or None, default None
        Student-t degrees of freedom for robust errors, sampled as a normal
        scale mixture; ``None`` for Gaussian errors.
    """

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        W_sparse: sp.csr_matrix,
        priors: GaussianGibbsPriors,
        logdet: Logdet | None,
        feature_names: list[str],
        model_type: str,
        Wy: np.ndarray | None = None,
        logdet_method: str | None = None,
        T: int = 1,
        logdet_adapt: bool = False,
        nu: float | None = None,
        jacobian_T: int | None = None,
        jacobian_shift: float = 0.0,
        n_eff: int | None = None,
    ):
        self.y = y
        self.X = X
        self.W_sparse = W_sparse
        self.Wy = Wy
        self.priors = priors
        self.logdet = logdet
        self.feature_names = feature_names
        self.model_type = model_type
        self.spatial_name = "rho" if model_type in ("sar", "sdm") else "lam"
        self.logdet_method = logdet_method
        self.T = int(T)
        self.logdet_adapt = bool(logdet_adapt)
        self.nu = None if nu is None else float(nu)
        self.warmup_jacobian = None
        self.n, self.k = X.shape
        # Fixed-effects panels (Lee & Yu 2010): the Jacobian multiplier (T
        # still slices the per-period block of ``I_T ⊗ W``), the time-effects
        # term's coefficient, and the independent observations σ² counts.
        self.jacobian_T = self.T if jacobian_T is None else int(jacobian_T)
        self.jacobian_shift = float(jacobian_shift)
        self.n_eff = self.n if n_eff is None else int(n_eff)

    def fit(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: int | None = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
        backend: str = "jax",
        slice_width: float | None = None,
        log_likelihood: bool = False,
    ) -> xr.DataTree:
        """Run Gibbs chains and assemble DataTree.

        Parameters
        ----------
        draws : int, default 2000
            Number of post-warmup draws per chain.
        tune : int, default 1000
            Number of warmup (burn-in) draws per chain.
        chains : int, default 4
            Number of independent chains.
        random_seed : int or None
            Seed for reproducibility.
        thin : int, default 1
            Keep every ``thin``-th draw after warmup.
        n_jobs : int, default -1
            Number of parallel workers for the NumPy path.
            ``-1`` uses all CPUs.  When ``n_jobs=1``, chains run
            sequentially with progress bars.  When ``n_jobs>1``
            (or ``-1``), chains run in parallel via ``joblib``.
            Ignored for the JAX path, whose chains run vectorized under
            ``jax.vmap``.
        progressbar : bool, default True
            Show per-chain progress bars.
        backend : {"jax", "numpy"}
            Where the chains run.
        slice_width : float or None, default None
            Initial step-out width for the ρ/λ slice sampler on JAX, by default
            a tenth of the prior's range.  NumPy chains adapt their own.
        log_likelihood : bool, default False
            Store the pointwise log-likelihood (one value per draw and
            observation) for LOO/WAIC, as PyMC's
            ``idata_kwargs={"log_likelihood": True}`` does.

        Returns
        -------
        xr.DataTree
            With ``posterior`` and ``observed_data`` groups, and
            ``log_likelihood`` when requested.
        """
        jax = backend == "jax"
        wj = self.warmup_jacobian = self._warmup_jacobian()
        if wj is not None:
            # Deliberately cheap (see WarmupJacobian.initial): the draws under it
            # are discarded, so it only has to steer the chains to the right
            # neighborhood.  Halfway through warmup it is refitted where the
            # chains settled, and frozen before any retained draw, the same
            # discipline as step-size or slice-width adaptation.
            self.logdet = wj.initial(tune)
        elif self.logdet is None:
            raise RuntimeError(
                "No log-determinant: the model skipped fitting one for a warmup "
                "adaptation that is not going to happen. This is a wiring bug: "
                "sampler_fits_logdet and GaussianGibbs._warmup_jacobian disagree."
            )

        _log.info(
            f"{'JAX ' if jax else ''}Gibbs sampling ({chains} chains, 3-block: "
            f"β, σ², {self.spatial_name} by slice)"
        )
        t_start = time.time()
        run = dict(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=random_seed,
            thin=thin,
            progressbar=progressbar,
            log_likelihood=log_likelihood,
        )
        if jax:
            results = self._jax_chains(slice_width=slice_width, **run)
        else:
            results = self._numpy_chains(n_jobs=n_jobs, **run)
        idata = self._assemble_idata(results, log_likelihood)
        if wj is not None:
            wj.record(idata, idata.posterior[self.spatial_name].values)
        _log.info(
            f"Sampling {chains} chains for {tune} tune and {draws} draw "
            f"iterations ({chains * tune:,} + {chains * draws:,} draws total) "
            f"took {time.time() - t_start:.0f} seconds."
        )
        return idata

    def _numpy_chains(
        self, *, chains, random_seed, log_likelihood, n_jobs, **run
    ) -> list[dict]:
        """The chains on NumPy, one worker process each unless ``n_jobs=1``."""
        midpoint = None
        if self.warmup_jacobian is not None:
            midpoint = logdet_sweep_midpoint(
                [(self.warmup_jacobian, _chain_rho, GaussianChain.set_logdet)]
            )
        return run_sweep_chains(
            partial(GaussianChain, self.y, self.X, self._build_cache(), self.priors),
            seeds=spawn_chain_seeds(random_seed, chains),
            midpoint=midpoint,
            pointwise=log_likelihood,
            n_jobs=n_jobs,
            model_type=self.model_type,
            **run,
        )

    def _jax_chains(self, *, chains, random_seed, slice_width, **run) -> list[dict]:
        """The chains on JAX, vectorized on one device."""
        from ._jax import run_chains_jax_gibbs_vectorized

        wj = self.warmup_jacobian
        XtX_cho = cho_factor(self.X.T @ self.X)
        return run_chains_jax_gibbs_vectorized(
            y=self.y,
            X=self.X,
            W_sparse=self.W_sparse,
            Wy=self.Wy,
            logdet_param_fn=jax_evaluator(self.logdet.kind, self.logdet.T),
            logdet_params=self.logdet.jax_params(None if wj is None else wj.capacity),
            # Late-bound: a refit replaces ``self.logdet`` partway through the
            # run, and the retained draws' log-likelihood must follow it.
            logdet_vec_fn=lambda rho: self.logdet.values(rho),
            priors=self.priors,
            init=initialize(self.y, self.X, XtX_cho, self.priors),
            jax_seeds=jax_chain_seeds(random_seed, chains),
            model_type=self.model_type,
            slice_width=slice_width,
            refit_hook=self._jax_adaptation_hook(wj)
            if wj is not None and wj.adapts(run["tune"])
            else None,
            nu=self.nu,
            n_eff=self.n_eff,
            jacobian_shift=self.jacobian_shift,
            **run,
        )

    # ------------------------------------------------------------------
    # Warmup adaptation of the log-determinant
    # ------------------------------------------------------------------

    def _warmup_jacobian(self) -> WarmupJacobian | None:
        """The warmup log-determinant for this run, or ``None`` when nothing adapts.

        Construction is lazy, with no factorization until evaluators are built, so
        this is cheap to call unconditionally.
        """
        if self.W_sparse is None or not self.logdet_adapt:
            return None
        from ..._logdet._config import resolve_logdet_method

        n_units = self.W_sparse.shape[0] // self.T
        W = self.W_sparse[:n_units, :n_units] if self.T > 1 else self.W_sparse
        if resolve_logdet_method(self.logdet_method, n=n_units, W=W) == "stoch_cheb":
            return WarmupProbes.for_sampler(
                self.W_sparse,
                T=self.T,
                jacobian_T=self.jacobian_T,
                rho_min=self.priors.rho_lower,
                rho_max=self.priors.rho_upper,
            )
        wj = WarmupJacobian.for_sampler(
            self.W_sparse,
            self.logdet_method,
            T=self.T,
            jacobian_T=self.jacobian_T,
            rho_min=self.priors.rho_lower,
            rho_max=self.priors.rho_upper,
        )
        return wj if wj.active else None

    def _jax_adaptation_hook(self, wj: WarmupJacobian):
        """The hook a JAX runner calls halfway through warmup, with ρ by chain.

        Returns ``(params, rho_min, rho_max)`` for the adapted fit, or ``None`` to keep
        the installed one.  The parameters keep the shape of the warmup fit's, so the
        compiled step is reused.  The retained draws are produced under the adapted
        fit, so their pointwise log-likelihood switches to it too.
        """

        def _hook(rho_by_chain, *, draws, chains):
            adapted = wj.adapt(rho_by_chain, draws=draws, chains=chains)
            if adapted is None:
                return None
            self.logdet = adapted
            return adapted.jax_params(wj.capacity), adapted.rho_min, adapted.rho_max

        return _hook

    def _build_cache(self) -> GaussianGibbsCache:
        """Build the GibbsCache from model data."""
        XtX = self.X.T @ self.X
        XtX_cho = cho_factor(XtX)

        # Precompute Wy for all model types (SAR uses it directly,
        # SEM/SDEM use it for sigma2 and collapsed density)
        Wy = self.Wy if self.Wy is not None else self.W_sparse @ self.y

        # Precompute y-side inner products for ALL model types.
        # SAR/SDM need them for the O(k) collapsed ρ density (Phase 1 perf:
        # eliminates O(nk) per slice evaluation).  SEM/SDEM need them for
        # both the collapsed λ density and the β block (Phase 2 perf:
        # eliminates O(nk²) per Gibbs iteration).
        yty = float(self.y @ self.y)
        yTWy = float(self.y @ Wy)
        WyTWy = float(Wy @ Wy)
        XTy = self.X.T @ self.y  # (k,)
        XTWy = self.X.T @ Wy  # (k,)

        # WX-side quantities only needed for SEM/SDEM
        WX = None
        XtWX = None
        WXtWX = None
        WXTy = None
        WXTWy = None
        if self.model_type in ("sem", "sdem"):
            WX = self.W_sparse @ self.X  # (n, k)
            XtWX = self.X.T @ WX  # (k, k)
            WXtWX = WX.T @ WX  # (k, k)
            WXTy = WX.T @ self.y  # (k,)
            WXTWy = WX.T @ Wy  # (k,)

        return GaussianGibbsCache(
            XtX=XtX,
            XtX_cho=XtX_cho,
            logdet=self.logdet,
            rho_lower=self.priors.rho_lower,
            rho_upper=self.priors.rho_upper,
            model_type=self.model_type,
            Wy=Wy,
            W_sparse=self.W_sparse,
            WX=WX,
            XtWX=XtWX,
            WXtWX=WXtWX,
            yty=yty,
            yTWy=yTWy,
            WyTWy=WyTWy,
            XTy=XTy,
            XTWy=XTWy,
            WXTy=WXTy,
            WXTWy=WXTWy,
            nu=self.nu,
            n_eff=self.n_eff,
            jacobian_shift=self.jacobian_shift,
        )

    def _assemble_idata(
        self, chain_results: list[dict], log_likelihood: bool
    ) -> xr.DataTree:
        """Convert chain output dicts to DataTree.

        Parameters
        ----------
        chain_results : list of dict
            One dict per chain, each containing parameter trace arrays.

        Returns
        -------
        xr.DataTree
        """
        spatial_param = self.spatial_name

        # Stack chain results
        posterior_samples = {}
        for key in [spatial_param, "sigma"]:
            arrays = [c[key] for c in chain_results]
            posterior_samples[key] = np.stack(arrays, axis=0)  # (chains, n_keep)

        # Also expose sigma² so downstream consumers (e.g. bridge sampling) can
        # evaluate the PyMC model logp, which treats sigma² as the free RV.
        posterior_samples["sigma2"] = posterior_samples["sigma"] ** 2

        # beta has shape (n_keep, k) per chain
        posterior_samples["beta"] = np.stack(
            [c["beta"] for c in chain_results], axis=0
        )  # (chains, n_keep, k)

        # Feature names for coords
        coords = {"coefficient": self.feature_names}
        dims = {"beta": ["coefficient"]}

        # Sample stats: acceptance rate, and — when the pointwise
        # log-likelihood was stored — its per-draw sum ``lp`` (which includes
        # the Jacobian correction for SAR/SEM).  Broadcasting the per-chain
        # ``mh_accept_rate`` scalar across draws gives ArviZ a uniform
        # ``(chain, draw)``-shaped stat without per-step tracking.
        n_keep = posterior_samples[spatial_param].shape[1]
        accept_per_chain = np.array(
            [c.get("mh_accept_rate", 1.0) for c in chain_results],
            dtype=np.float64,
        )
        acceptance_rate = np.broadcast_to(
            accept_per_chain[:, None], (len(chain_results), n_keep)
        ).copy()
        sample_stats = {"acceptance_rate": acceptance_rate}
        pointwise = None
        if log_likelihood:
            log_lik = np.stack(
                [c["log_lik"] for c in chain_results], axis=0
            )  # (chains, n_keep, n)
            sample_stats["lp"] = log_lik.sum(axis=-1)
            pointwise = {"obs": log_lik}

        idata = gibbs_to_inference_data(
            posterior_samples=posterior_samples,
            log_likelihood=pointwise,
            observed_data={"obs": self.y},
            coords=coords,
            dims=dims,
            sample_stats=sample_stats,
        )

        return idata
