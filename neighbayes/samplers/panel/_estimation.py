"""The Gibbs sampler of the random-effects panels, from data to a DataTree."""

from __future__ import annotations

import logging
import time
from functools import partial

import numpy as np

from ..._lazy_deps import xr
from ..._logdet import Logdet
from ..._logdet._probe_check import WarmupProbes
from ...models.priors import REGibbsPriors
from .._utils._idata import gibbs_to_inference_data
from .._utils._seeds import jax_chain_seeds, spawn_chain_seeds
from .._utils._sweeps import logdet_sweep_midpoint, run_sweep_chains
from ._core import PanelChain
from ._model import Spec, panel_data, start

_log = logging.getLogger(__name__)


class REGibbs:
    """The random-effects sampler for one panel's data.

    Parameters
    ----------
    spec : Spec
        The model's structure.
    y : ndarray of shape (N * T,)
        The outcome, stacked by period, then unit.
    Z : ndarray of shape (N * T, k)
        The design: the covariates, then any period dummies.
    W : csr_matrix of shape (N, N)
        One period's weights.
    priors : REGibbsPriors
        Prior hyperparameters, one per column of ``Z`` for the coefficients.
    feature_names : list of str
        The covariates' names.  The columns of ``Z`` beyond them are the period
        dummies, reported as ``time_effect``.
    logdet : Logdet or None
        ``log|I - rW|`` of one period; ``None`` when no parameter needs it, or
        when ``probes`` fits it.
    probes : WarmupProbes or None
        Sizes a stochastic log-determinant's probe pool halfway through warmup.
    period_labels : list of str
        The period dummies' labels.
    """

    def __init__(
        self,
        spec: Spec,
        y: np.ndarray,
        Z: np.ndarray,
        W,
        priors: REGibbsPriors,
        *,
        feature_names: list[str],
        logdet: Logdet | None = None,
        probes: WarmupProbes | None = None,
        period_labels: list[str] = (),
    ):
        self.y = np.asarray(y, dtype=np.float64)
        self.Z = np.asarray(Z, dtype=np.float64)
        self.W, self.priors = W, priors
        self.logdet, self.probes = logdet, probes
        self.feature_names = list(feature_names)
        self.period_labels = list(period_labels)
        self.spec = spec
        #: The spatial parameters' names, each estimated with ``W``'s log-determinant.
        self.spatial_names = [
            *({"lag": ["rho"], "error": ["lam"], None: []}[spec.process]),
            *(["unit_effect_lam"] if spec.spatial else []),
        ]

    def fit(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: int | None = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
        backend: str = "numpy",
    ) -> xr.DataTree:
        """Run the chains and return their draws.

        Parameters
        ----------
        draws, tune, chains : int
            Post-warmup draws, warmup sweeps, and number of chains.
        random_seed : int, optional
            Seed for reproducibility.
        thin : int, default 1
            Keep every ``thin``-th draw after warmup.
        n_jobs : int, default -1
            Worker processes on NumPy; ``-1`` uses every CPU.
        progressbar : bool, default True
            Show progress bars.
        backend : {"numpy", "jax"}
            Where the chains run.

        Returns
        -------
        xarray.DataTree
            With ``posterior`` and ``observed_data`` groups.
        """
        logdet = self.logdet
        if self.probes is not None:
            # Warmup starts on a small probe pool, sized halfway on where the
            # chains settled, before any retained draw.
            self.probes.initial(tune)
            logdet = self.probes.logdet
        data, pattern = panel_data(self.spec, self.y, self.Z, self.W, self.priors)
        x0 = start(self.spec, self.y, self.Z, data)
        t_start = time.time()
        run = dict(draws=draws, tune=tune, thin=thin, progressbar=progressbar)
        args = (self.spec, data, pattern, self.W, x0)
        if backend == "jax":
            from ._jax import run_panel_jax

            results = run_panel_jax(
                *args,
                logdet,
                seeds=jax_chain_seeds(random_seed, chains),
                probes=self.probes,
                **run,
            )
        else:
            results = run_sweep_chains(
                partial(PanelChain, *args, None if logdet is None else logdet.value),
                seeds=spawn_chain_seeds(random_seed, chains),
                midpoint=self._numpy_midpoint(),
                n_jobs=n_jobs,
                model_type="panel",
                **run,
            )
        idata = self._assemble_idata(results)
        if self.probes is not None:
            self.probes.record(idata, idata.posterior[self.spatial_names[0]].values)
        _log.info(
            f"Sampling {chains} chains for {tune} tune and {draws} draw "
            f"iterations ({chains * tune:,} + {chains * draws:,} draws total) "
            f"took {time.time() - t_start:.0f} seconds."
        )
        return idata

    def _numpy_midpoint(self):
        """The probe pool's sizing, on every spatial parameter of ``W``."""
        if self.probes is None:
            return None
        arms = []
        if self.spec.process:
            arms.append((self.probes, _chain_par, PanelChain.set_logdet))
        if self.spec.spatial:
            arms.append((self.probes, _chain_lam, PanelChain.set_logdet))
        return logdet_sweep_midpoint(arms)

    def _assemble_idata(self, chains: list[dict]) -> xr.DataTree:
        """The chains' draws, the coefficients split from the period effects."""

        def stack(name):
            return np.stack([np.asarray(c[name]) for c in chains])

        k = len(self.feature_names)
        block = stack("beta")
        posterior = {name: stack(name) for name in self.spatial_names}
        posterior |= {name: stack(name) for name in ("sigma", "unit_effect_sd")}
        posterior |= {"beta": block[..., :k], "unit_effect": stack("unit_effect")}
        coords = {"coefficient": self.feature_names, "unit": list(range(self.spec.N))}
        dims = {"beta": ["coefficient"], "unit_effect": ["unit"]}
        if self.period_labels:
            posterior["time_effect"] = block[..., k:]
            coords["time"] = self.period_labels
            dims["time_effect"] = ["time"]
        return gibbs_to_inference_data(
            posterior_samples=posterior,
            observed_data={"obs": self.y},
            coords=coords,
            dims=dims,
        )


def _chain_par(chain) -> float:
    return chain.par


def _chain_lam(chain) -> float:
    return chain.lam
