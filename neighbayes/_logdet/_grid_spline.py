"""Grid-and-spline log-determinant: the incumbent precompute-then-interpolate baseline.

The Spatial Econometrics Toolbox (LeSage 2021; Pace and Barry 1997; LeSage and
Pace 2009) evaluates ``log|I - rho W|`` exactly by sparse LU on an equispaced
grid of ``n_grid`` values of rho, then interpolates with a cubic spline during
estimation.  It is carried here so the literature baseline can be run through
the same model API as the methods that replace it, rather than only in a
benchmark harness.

The grid count is fixed by convention rather than derived from the function --
that is the property the Bernstein-ellipse order rule and AAA are meant to
remove -- so ``n_grid`` defaults to the toolbox's 100 and is not adaptive.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .._sparse_lu import LULogdet
from ._representations import SplineLogdet


def grid_spline_logdet_precompute(
    W,
    rho_min: float = -1.0,
    rho_max: float = 1.0,
    n_grid: int = 100,
) -> SplineLogdet:
    """Exact LU log-determinants on ``n_grid`` equispaced nodes, then a cubic spline.

    Uses the same evaluator as :func:`aaa_logdet_precompute`, so the symbolic
    analysis is computed once and each node costs one numeric refactorization.
    A comparison against AAA at equal ``n_grid`` therefore
    isolates the interpolant, not the LU backend.

    Parameters
    ----------
    W : array-like or scipy.sparse matrix
        Spatial weights matrix (dense or sparse, non-symmetric OK).
    rho_min, rho_max : float
        Endpoints of the interpolation interval.  A cubic spline does not
        extrapolate meaningfully, so evaluation outside is clipped.
    n_grid : int, default 100
        Number of exact factorizations, fixed by convention.
    """
    from scipy.interpolate import CubicSpline

    if n_grid < 4:
        raise ValueError(f"n_grid must be at least 4 for a cubic spline, got {n_grid}")
    if not rho_max > rho_min:
        raise ValueError(f"rho_max must exceed rho_min, got [{rho_min}, {rho_max}]")

    logdet_at = LULogdet(sp.csc_matrix(W))
    rhos = np.linspace(float(rho_min), float(rho_max), int(n_grid))
    vals = np.array([logdet_at(r) for r in rhos])
    return SplineLogdet(CubicSpline(rhos, vals))
