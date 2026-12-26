"""Run the NumPy samplers' chains, in worker processes or one after another.

Workers are ``joblib``'s loky processes, which report progress through a
shared-memory block of counters.  Warnings a worker raises are relayed to the
parent, which raises each distinct one once.
"""

from __future__ import annotations

import gc
import os
import threading
import warnings
from contextlib import contextmanager
from multiprocessing import shared_memory
from typing import Callable

import numpy as np

from ._progress import (
    GibbsProgressBarManager,
    _ParallelProgressRenderer,
    _SharedCounterReporter,
)


def _run_in_worker(chain_fn, chain_id, seed, reporter):
    """``(chain_fn(...), warnings)``, the warnings as picklable pairs.

    A loky worker's warnings go to its own stderr, which a notebook never
    shows; returning them lets :func:`run_chains` raise them in the parent,
    under the parent's warning filters.
    """
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            result = chain_fn(chain_id, seed, reporter)
    finally:
        if reporter is not None:
            reporter.close()
    return result, [(w.category, str(w.message)) for w in caught]


def _unpack_relayed(outputs) -> list:
    """The chains' results, raising each distinct relayed warning once."""
    relayed = {(cat, text): None for _, records in outputs for cat, text in records}
    for category, text in relayed:
        # stacklevel 3: this function, run_chains, then run_chains' caller.
        warnings.warn(text, category, stacklevel=3)
    return [result for result, _ in outputs]


@contextmanager
def _shared_progress(chains: int, *, draws: int, tune: int, model_type: str):
    """One progress reporter per chain, drawn from this process.

    A worker writes two int64 per sweep, its iteration and whether it is tuning,
    to a ``(chains, 2)`` shared block, which a thread here polls at 10 Hz.
    """
    shm = shared_memory.SharedMemory(create=True, size=chains * 2 * 8)
    try:
        counters = np.ndarray((chains, 2), dtype=np.int64, buffer=shm.buf)
        counters[:] = [0, 1]
        del counters  # the block cannot close while a view of it lives
        renderer = _ParallelProgressRenderer(
            n_chains=chains, draws=draws, tune=tune, model_type=model_type
        )
        stop = threading.Event()
        poll = threading.Thread(
            target=renderer.poll,
            args=(shm.name, stop),
            kwargs={"interval": 0.1},
            daemon=True,
        )
        with renderer:
            poll.start()
            try:
                yield [
                    _SharedCounterReporter(shm.name, c, chains) for c in range(chains)
                ]
            finally:
                stop.set()
                poll.join(timeout=5.0)
    finally:
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


def run_chains(
    chain_fn: Callable,
    seeds: list,
    *,
    draws: int,
    tune: int,
    n_jobs: int = -1,
    progressbar: bool = True,
    model_type: str = "gibbs",
    reuse_workers: bool = False,
) -> list:
    """``chain_fn(chain_id, seed, progress)`` for each seed; its results in order.

    Parameters
    ----------
    chain_fn : callable
        Runs one chain, calling ``progress.update(chain_id, iteration,
        tuning=...)`` as it goes, unless ``progress`` is ``None``.
    seeds : list
        One seed per chain.
    draws, tune : int
        Sweeps per chain, for the progress bars.
    n_jobs : int, default -1
        Worker processes, at most one per chain; ``-1`` uses every CPU and ``1``
        runs the chains in this process, one after another.
    progressbar : bool, default True
        Show per-chain progress bars.
    model_type : str
        The model named in the progress announcement.
    reuse_workers : bool, default False
        Keep the worker pool of the call just before this one, which must have
        used the same number of chains and jobs: its workers already carry the
        right thread limits, so respawning them would only cost their launch.
    """
    chains = len(seeds)
    if n_jobs == 1:
        with GibbsProgressBarManager(
            chains=chains,
            draws=draws,
            tune=tune,
            progressbar=progressbar,
            model_type=model_type,
        ) as progress:
            results = []
            for chain_id, seed in enumerate(seeds):
                progress.start_chain(chain_id)
                results.append(chain_fn(chain_id, seed, progress))
            return results

    from joblib import Parallel, delayed, parallel_config

    cpus = os.cpu_count() or 1
    workers = min(cpus if n_jobs is None or n_jobs < 0 else n_jobs, chains)
    if not reuse_workers:
        # A reused worker keeps the thread limits it was spawned with, and with
        # none can deadlock in macOS Accelerate after many parallel calls.
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor(reuse=True).shutdown(wait=True)
        # Earlier fits' CHOLMOD factors hold C memory that the collector is
        # slow to notice.
        gc.collect()

    def run(reporters):
        # Each worker's BLAS and OpenMP get an even share of the CPUs.
        with parallel_config(
            backend="loky", inner_max_num_threads=max(1, cpus // workers)
        ):
            return Parallel(n_jobs=workers)(
                delayed(_run_in_worker)(chain_fn, chain_id, seed, reporters[chain_id])
                for chain_id, seed in enumerate(seeds)
            )

    if progressbar:
        with _shared_progress(
            chains, draws=draws, tune=tune, model_type=model_type
        ) as reporters:
            outputs = run(reporters)
    else:
        outputs = run([None] * chains)
    return _unpack_relayed(outputs)
