"""The Gibbs sampler of the random-effects SAR and SEM panels, from data to a DataTree."""

from __future__ import annotations

import logging
import time
from functools import partial

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor

from ..._lazy_deps import xr
from ..._logdet import Logdet
from ..._logdet._probe_check import WarmupProbes
from .._utils._idata import gibbs_to_inference_data
from .._utils._seeds import spawn_chain_seeds
from .._utils._sweeps import logdet_sweep_midpoint, run_sweep_chains
from ._re_core import REChain, REGibbsCache, REGibbsPriors, _sem_re_alpha_structure

_log = logging.getLogger(__name__)


def _chain_rho(chain) -> float:
    return chain.state.rho


class REGibbs:
    """The random-effects Gibbs sampler (β, σ², α, σ_α², ρ/λ) for one model's data.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Response vector.
    X : ndarray of shape (n, k)
        Design matrix.
    W_sparse : csr_matrix of shape (n, n)
        Row-standardized spatial weights matrix.
    priors : REGibbsPriors
        Prior hyperparameters.
    logdet : Logdet or None
        The panel Jacobian's ``T·log|I - ρW|``; ``None`` for a stochastic one,
        which the sampler fits.
    feature_names : list of str
        Names for the columns of X (for DataTree coords).
    model_type : str
        One of "sar", "sem".
    N : int
        Number of cross-sectional units.
    T : int
        Number of time periods.
    unit_idx : ndarray of shape (n,)
        Maps observation index to unit index.
    Wy : ndarray of shape (n,) or None
        W @ y, which the SAR needs.
    logdet_method : str or None
        How ``logdet`` was fitted.
    logdet_adapt : bool, default True
        Size a stochastic log-determinant's probe pool halfway through warmup
        (:class:`~neighbayes._logdet._probe_check.WarmupProbes`); ``logdet``
        may then be ``None``.
    """

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        W_sparse: sp.csr_matrix,
        priors: REGibbsPriors,
        logdet: Logdet | None,
        feature_names: list[str],
        model_type: str,
        N: int,
        T: int,
        unit_idx: np.ndarray,
        Wy: np.ndarray | None = None,
        logdet_method: str | None = None,
        logdet_adapt: bool = True,
    ):
        self.y = y
        self.X = X
        self.W_sparse = W_sparse
        self.Wy = Wy
        self.priors = priors
        self.logdet = logdet
        self.feature_names = feature_names
        self.model_type = model_type
        self.spatial_name = "rho" if model_type == "sar" else "lam"
        self.N = N
        self.T = T
        self.unit_idx = unit_idx
        self.logdet_method = logdet_method
        self.logdet_adapt = bool(logdet_adapt)
        self.warmup_probes = None
        self.n, self.k = X.shape

    def fit(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: int | None = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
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
            Number of parallel workers. ``-1`` uses all CPUs.
        progressbar : bool, default True
            Show per-chain progress bars.

        Returns
        -------
        xr.DataTree
            With ``posterior``, ``log_likelihood``, and ``observed_data``
            groups.
        """
        cache = self._build_cache()
        # A stochastic log-determinant starts warmup on a small probe pool and
        # sizes it halfway, on where the chains settled, before any retained draw.
        probes = self.warmup_probes = self._warmup_probes()
        midpoint = None
        if probes is not None:
            cache.logdet = probes.initial(tune)
            midpoint = logdet_sweep_midpoint([(probes, _chain_rho, REChain.set_logdet)])

        _log.info(
            f"RE Gibbs sampling ({chains} chains, 5-block: β, σ², α, σ_α², "
            f"{self.spatial_name})"
        )
        t_start = time.time()
        chain_results = run_sweep_chains(
            partial(REChain, self.y, self.X, cache, self.priors),
            seeds=spawn_chain_seeds(random_seed, chains),
            draws=draws,
            tune=tune,
            thin=thin,
            midpoint=midpoint,
            pointwise=log_likelihood,
            n_jobs=n_jobs,
            progressbar=progressbar,
            model_type=f"re_{self.model_type}",
        )
        idata = self._assemble_idata(chain_results, log_likelihood=log_likelihood)
        if probes is not None:
            probes.record(idata, idata.posterior[self.spatial_name].values)
        _log.info(
            f"Sampling {chains} chains for {tune} tune and {draws} draw "
            f"iterations ({chains * tune:,} + {chains * draws:,} draws total) "
            f"took {time.time() - t_start:.0f} seconds."
        )
        return idata

    def _warmup_probes(self):
        """The probe check of a stochastic log-determinant, or ``None`` for any other."""
        if not self.logdet_adapt or self.logdet_method != "stoch_cheb":
            return None
        return WarmupProbes.for_sampler(
            self.W_sparse,
            T=self.T,
            rho_min=self.priors.rho_lower,
            rho_max=self.priors.rho_upper,
        )

    def _build_cache(self) -> REGibbsCache:
        """Build the REGibbsCache from model data."""
        XtX = self.X.T @ self.X
        XtX_cho = cho_factor(XtX)

        # SEM-RE: the λ-independent pieces of the sparse α precision, on one
        # fixed pattern so each chain's CHOLMOD factor is analyzed once.
        sem_alpha = None
        if self.model_type == "sem" and self.W_sparse is not None:
            sem_alpha = _sem_re_alpha_structure(self.W_sparse, self.unit_idx, self.N)

        return REGibbsCache(
            XtX=XtX,
            XtX_cho=XtX_cho,
            logdet=self.logdet,
            rho_lower=self.priors.rho_lower,
            rho_upper=self.priors.rho_upper,
            model_type=self.model_type,
            Wy=self.Wy,
            W_sparse=self.W_sparse,
            N=self.N,
            T=self.T,
            unit_idx=self.unit_idx,
            unit_counts=np.bincount(self.unit_idx, minlength=self.N).astype(np.float64),
            sem_alpha=sem_alpha,
        )

    def _assemble_idata(
        self,
        chain_results: list[dict],
        *,
        log_likelihood: bool = False,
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
        for key in [spatial_param, "sigma", "unit_effect_sd"]:
            arrays = [c[key] for c in chain_results]
            posterior_samples[key] = np.stack(arrays, axis=0)  # (chains, n_keep)

        # beta has shape (n_keep, k) per chain
        posterior_samples["beta"] = np.stack(
            [c["beta"] for c in chain_results], axis=0
        )  # (chains, n_keep, k)

        # alpha has shape (n_keep, N) per chain
        posterior_samples["unit_effect"] = np.stack(
            [c["unit_effect"] for c in chain_results], axis=0
        )  # (chains, n_keep, N)

        # Feature names for coords
        coords = {
            "coefficient": self.feature_names,
            "unit": list(range(self.N)),
        }
        dims = {
            "beta": ["coefficient"],
            "unit_effect": ["unit"],
        }

        # Log-likelihood, shape (chains, n_keep, n), only when requested.
        ll = None
        if log_likelihood:
            ll = {"obs": np.stack([c["log_lik"] for c in chain_results], axis=0)}

        idata = gibbs_to_inference_data(
            posterior_samples=posterior_samples,
            log_likelihood=ll,
            observed_data={"obs": self.y},
            coords=coords,
            dims=dims,
        )

        return idata
