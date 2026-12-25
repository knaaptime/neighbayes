r"""Starting values for the reduced-form samplers, shared by their two backends."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..._sparse_lu import CachedSparseSolver


class GibbsStart(NamedTuple):
    """Where one chain starts.  Models without a dispersion ignore ``alpha``."""

    beta: np.ndarray
    rho: float
    alpha: float = 1.0


def intercept_column(X: np.ndarray) -> int:
    """The first column of ones in ``X``, or −1."""
    ones = np.flatnonzero(np.all(X == 1.0, axis=0))
    return int(ones[0]) if ones.size else -1


class ProfileStart:
    r"""Starts jittered about the best Gaussian fit of ``y`` on :math:`(I - \rho W)^{-1}X`.

    At high :math:`\rho` the filter amplifies :math:`X\beta`, so the intercept is far
    smaller than at :math:`\rho = 0`, and a chain started at the origin does not find
    the mode.  So :math:`\rho` and :math:`\beta` start where least squares fits best
    over a grid of positive :math:`\rho`.  :math:`\alpha` starts at the
    inverse residual variance, which is what it is for large means when ``y`` is a
    log count: :math:`\operatorname{Var}(\log y) \approx 1/\alpha`.

    Parameters
    ----------
    y : ndarray, shape (m,)
        What least squares fits, on ``rows``: a log count, or a binary outcome.
    X : ndarray, shape (n, k)
    W : scipy.sparse matrix, shape (n, n)
    lower, upper : float
        The support of :math:`\rho`.
    rows : boolean ndarray of shape (n,), optional
        The rows ``y`` covers.  The filter mixes every row, so all of ``X`` passes
        through it first.
    """

    def __init__(self, y, X, W, lower: float, upper: float, rows=None):
        solver = CachedSparseSolver([W], X.shape[0])
        rows = slice(None) if rows is None else rows
        self.lower, self.upper = lower, upper
        self.beta, self.rho, best = np.zeros(X.shape[1]), 0.0, np.inf
        for rho in upper * np.linspace(0.05, 0.95, 19):
            Xt = solver.solve([-rho], X)[rows]
            beta = np.linalg.lstsq(Xt, y, rcond=None)[0]
            s2 = float(np.mean((y - Xt @ beta) ** 2))
            if s2 < best:
                best, self.beta, self.rho = s2, beta, float(rho)
        self.alpha = float(np.clip(1.0 / max(best, 0.01), 0.5, 50.0))

    def draw(self, rng: np.random.Generator, jitter: float = 0.1) -> GibbsStart:
        """One start.  :math:`\rho`, whose posterior can be sharp, moves 0.02 at most."""
        beta = self.beta + jitter * rng.standard_normal(self.beta.size)
        rho = self.rho + min(jitter, 0.02) * rng.standard_normal()
        alpha = self.alpha * np.exp(jitter * rng.standard_normal())
        return GibbsStart(
            beta,
            float(np.clip(rho, self.lower + 0.01, self.upper - 0.01)),
            float(np.clip(alpha, 0.05, 50.0)),
        )
