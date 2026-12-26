"""The draw loop of the NumPy samplers, which are written as chain objects.

A chain object holds one chain's state and has ``sweep(tuning)``, one Gibbs
sweep, and ``draw(pointwise)``, its current values by name, with those that have
an entry per observation (log-likelihoods, utilities) only if ``pointwise``.
:func:`run_sweeps` runs it and keeps the draws.  Two samplers' chains compose
into a joint one by sweeping each in turn.

:func:`run_sweep_chains` runs several chains, as :func:`._jax_utils.run_chains_chunked`
does on JAX, with the same optional adaptation halfway through warmup on what
every chain did there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ._chains import run_chains


class _Moments:
    """The running mean and variance of a value (Welford)."""

    def __init__(self, value):
        self.count = 0
        self.mean = np.zeros(np.shape(value))
        self.m2 = np.zeros(np.shape(value))

    def add(self, value):
        self.count += 1
        delta = value - self.mean
        self.mean = self.mean + delta / self.count
        self.m2 = self.m2 + delta * (value - self.mean)

    @property
    def sd(self):
        return np.sqrt(self.m2 / max(self.count - 1, 1))


def run_sweeps(
    chain,
    *,
    draws: int,
    tune: int,
    thin: int = 1,
    chain_id: int = 0,
    progress=None,
    pointwise: bool = False,
    summarize: tuple[str, ...] = (),
) -> dict:
    """``tune`` warmup sweeps, then ``draws``, keeping every ``thin``-th.

    Returns each of ``chain.draw``'s values stacked over the kept draws; of those
    named in ``summarize``, only ``{name}_moments``, their mean and sd stacked.
    """
    n_keep = draws // thin
    first = chain.draw(pointwise)
    moments = {name: _Moments(first[name]) for name in summarize if name in first}
    kept = {
        name: np.empty((n_keep,) + np.shape(value))
        for name, value in first.items()
        if name not in moments
    }
    for it in range(tune + draws):
        chain.sweep(tuning=it < tune)
        idx, skipped = divmod(it - tune, thin)
        if it >= tune and not skipped and idx < n_keep:
            for name, value in chain.draw(pointwise).items():
                if name in moments:
                    moments[name].add(value)
                else:
                    kept[name][idx] = value
        if progress is not None:
            progress.update(chain_id, it, tuning=it < tune)
    for name, m in moments.items():
        kept[f"{name}_moments"] = np.stack([m.mean, m.sd])
    return kept


@dataclass(frozen=True)
class SweepMidpoint:
    """An adaptation :func:`run_sweep_chains` makes after ``tune // 2`` sweeps.

    ``keep(chain)`` is what to keep from each warmup sweep, a tuple of floats.
    ``adapt(kept, *, draws, chains)`` receives them as ``(chains, tune // 2,
    len(keep))``, chains apart, and returns ``apply(chain)``, the change made
    to every chain before the run resumes, or ``None``.
    """

    keep: Callable
    adapt: Callable


def run_sweep_chains(
    make_chain,
    *,
    seeds,
    draws: int,
    tune: int,
    thin: int = 1,
    midpoint: Optional[SweepMidpoint] = None,
    pointwise: bool = False,
    summarize: tuple[str, ...] = (),
    finish: Optional[Callable] = None,
    n_jobs: int = -1,
    progressbar: bool = True,
    model_type: str = "gibbs",
) -> list[dict]:
    """:func:`run_sweeps` on one chain per seed, ``midpoint`` halfway through warmup.

    ``make_chain(rng)`` builds a chain object.  With a midpoint, and ``tune >=
    2``, every chain runs its first ``tune // 2`` warmup sweeps and comes back
    with what ``midpoint.keep`` recorded; ``midpoint.adapt`` decides on all of
    it at once, and each chain resumes where it stopped, on its own random
    stream.  A midpoint that changes nothing leaves the draws as they would
    have been without it.  ``finish(chain)``, what a chain accumulated beyond
    its draws, is merged into its result.
    """
    chains = len(seeds)
    tune_a = tune // 2 if midpoint is not None and tune >= 2 else 0
    started = [None] * chains
    if tune_a:
        # Only ``keep`` goes to the workers; ``adapt`` may hold large state.
        keep = midpoint.keep

        def _warm(chain_id, seed, progress):
            chain = make_chain(np.random.default_rng(seed))
            kept = []
            for _ in range(tune_a):
                chain.sweep(tuning=True)
                kept.append(keep(chain))
            return {"chain": chain, "kept": np.asarray(kept, dtype=np.float64)}

        warm = run_chains(
            _warm,
            seeds,
            draws=tune_a,
            tune=0,
            n_jobs=n_jobs,
            progressbar=False,
        )
        started = [w["chain"] for w in warm]
        apply = midpoint.adapt(
            np.stack([w["kept"] for w in warm]), draws=draws, chains=chains
        )
        if apply is not None:
            for chain in started:
                apply(chain)

    def _run(chain_id, seed, progress):
        chain = started[chain_id]
        if chain is None:
            chain = make_chain(np.random.default_rng(seed))
        out = run_sweeps(
            chain,
            draws=draws,
            tune=tune - tune_a,
            thin=thin,
            chain_id=chain_id,
            progress=progress,
            pointwise=pointwise,
            summarize=summarize,
        )
        if finish is not None:
            out.update(finish(chain))
        return out

    return run_chains(
        _run,
        seeds,
        draws=draws,
        tune=tune - tune_a,
        n_jobs=n_jobs,
        progressbar=progressbar,
        model_type=model_type,
        # The warm phase just spawned this pool with the same worker count.
        reuse_workers=bool(tune_a),
    )


def logdet_sweep_midpoint(arms) -> SweepMidpoint:
    """The :class:`SweepMidpoint` that adapts log-determinants to the warmup posterior.

    ``arms`` lists ``(adapter, rho_of, set_logdet)``: a
    :class:`~neighbayes._logdet._warmup.WarmupJacobian` or
    :class:`~neighbayes._logdet._probe_check.WarmupProbes`, ``rho_of(chain)`` a
    spatial parameter, and ``set_logdet(chain, logdet)``, which installs the
    fit the adapter returns, if any, in every chain.  Arms that share an
    adapter, two spatial parameters on one W, take one fit.  The first half of
    the kept warmup, where the chains still walk to the posterior, is dropped.
    """
    groups: dict = {}
    for i, (adapter, _, _) in enumerate(arms):
        groups.setdefault(id(adapter), (adapter, []))[1].append(i)
    rho_ofs = [rho_of for _, rho_of, _ in arms]

    def keep(chain):
        return tuple(float(rho_of(chain)) for rho_of in rho_ofs)

    def adapt(kept, *, draws, chains):
        settled = kept[:, kept.shape[1] // 2 :]
        changes = []
        for adapter, idx in groups.values():
            by_param = np.moveaxis(settled[..., idx], -1, 0)
            logdet = adapter.adapt(by_param, draws=draws, chains=chains)
            if logdet is not None:
                changes.extend((arms[i][2], logdet) for i in idx)
        if not changes:
            return None

        def apply(chain):
            for set_logdet, logdet in changes:
                set_logdet(chain, logdet)

        return apply

    return SweepMidpoint(keep=keep, adapt=adapt)
