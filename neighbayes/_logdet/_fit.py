"""Fit ``log|I − ρW|`` once for each ``W``, method and interval."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp

from ._aaa import aaa_logdet_precompute, chol_aaa_logdet_precompute
from ._cheb_stochastic import cheb_stochastic_logdet_precompute, stochastic_series
from ._chol_cheb import chol_cheb_logdet_precompute, lu_cheb_logdet_precompute
from ._config import _eigen_hard_max_n, resolve_logdet_method
from ._grid_spline import grid_spline_logdet_precompute
from ._representations import EigenvalueLogdet, Logdet


def dense_for_eigen(W) -> np.ndarray:
    """``W`` as a dense array, refused where an eigendecomposition is hopeless."""
    n, limit = W.shape[0], _eigen_hard_max_n()
    if n > limit:
        raise ValueError(
            f"An eigendecomposition of W densifies it (n={n} > "
            f"NEIGHBAYES_LOGDET_EIGEN_HARD_MAX_N={limit}): O(n³) time and O(n²) "
            'memory. Use logdet_decomp="chol" (undirected W) or "lu" (directed W), '
            "or raise NEIGHBAYES_LOGDET_EIGEN_HARD_MAX_N."
        )
    return np.asarray(W.toarray(), dtype=np.float64)


def _fit_eigenvalue(W, rho_min, rho_max) -> EigenvalueLogdet:
    return EigenvalueLogdet(np.linalg.eigvals(dense_for_eigen(W)))


def _fit_stochastic(W, rho_min, rho_max):
    pre = cheb_stochastic_logdet_precompute(
        W, order=None, rho_min=rho_min, rho_max=rho_max, n_probes=50
    )
    return stochastic_series(pre, rho_min, rho_max)


_FITTERS = {
    "eigenvalue": _fit_eigenvalue,
    "chol_cheb": chol_cheb_logdet_precompute,
    "lu_cheb": lu_cheb_logdet_precompute,
    "stoch_cheb": _fit_stochastic,
    "chol_aaa": chol_aaa_logdet_precompute,
    "lu_aaa": aaa_logdet_precompute,
    "lu_spline": grid_spline_logdet_precompute,
}

#: The most recent fits.  Each is a few hundred numbers against up to seconds of
#: factorizations, and models on one ``W`` ask for the same one.  The stochastic
#: method draws its probes from a fixed seed, so the key determines it too.
_FITS: OrderedDict[tuple, Logdet] = OrderedDict()
_MAX_FITS = 64


def _signature(W: sp.csr_matrix) -> str:
    h = hashlib.blake2b(str(W.shape).encode(), digest_size=16)
    for a in (W.indptr, W.indices, W.data):
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def fit_key(
    W,
    method: str | None = None,
    rho_min: float = -1.0,
    rho_max: float = 1.0,
    T: int = 1,
) -> Logdet:
    """``T · log|I − ρW|`` on ``[rho_min, rho_max]``.

    Parameters
    ----------
    W : scipy.sparse matrix or array-like
        Spatial weights of one period.
    method : str, optional
        An internal key (:func:`._config.logdet_key`); ``None`` picks one from
        the size and symmetry of ``W``.
    rho_min, rho_max : float
        The interval the interpolating methods are fitted on, and valid on.
    T : int, default 1
        The number of periods.
    """
    W = sp.csr_matrix(W, dtype=np.float64)
    method = resolve_logdet_method(method, n=W.shape[0], W=W)
    rho_min, rho_max = float(rho_min), float(rho_max)
    key = (
        _signature(W),
        method,
        rho_min,
        rho_max,
        os.getenv("NEIGHBAYES_LOGDET_NODE_CAP"),
    )
    if key not in _FITS:
        _FITS[key] = _FITTERS[method](W, rho_min=rho_min, rho_max=rho_max)
        if len(_FITS) > _MAX_FITS:
            _FITS.popitem(last=False)
    _FITS.move_to_end(key)
    return _FITS[key].repeated(T)
