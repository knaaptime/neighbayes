"""Spatial filters ``U = (I_T ⊗ A(ρ))⁻¹X`` for the count panel kernel.

Each filter knows its ρ names, their box bounds, the admissible region, and how
to solve the per-period system for a time-first stacked ``(N·T, k)`` right-hand
side (``N`` groups per period).  One factorization of ``A`` covers all periods.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..._sparse_lu import CachedSparseSolver
from ..negbin_reduced._flow import (
    _stack_periods,
    _unstack_periods,
    flow_system_is_invertible,
    real_spectrum_bounds,
)


class NoFilter:
    """``A = I``: the aspatial model (ρ fixed at zero)."""

    names: tuple[str, ...] = ()

    def admissible(self, rho: dict) -> bool:
        return True

    def bounds(self, name: str) -> tuple[float, float]:
        raise KeyError(name)

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        return X

    def init(self, rng: np.random.Generator) -> dict:
        return {}


class FlowUnrestrictedFilter:
    """Unrestricted flow filter ``A = I − ρ_d W_d − ρ_o W_o − ρ_w W_w``."""

    names = ("rho_d", "rho_o", "rho_w")

    def __init__(
        self,
        Wd: sp.csr_matrix,
        Wo: sp.csr_matrix,
        Ww: sp.csr_matrix,
        W: sp.spmatrix,
        T: int,
        lower: float,
        upper: float,
        positive: bool,
    ):
        self.Wd, self.Wo, self.Ww = Wd, Wo, Ww
        self.Nf = Wd.shape[0]
        self.T = int(T)
        self.positive = bool(positive)
        self._bounds = (0.0 if positive else float(lower), float(upper))
        self.eig_min, self.eig_max = real_spectrum_bounds(W)
        self._lu = CachedSparseSolver([Wd, Wo, Ww], self.Nf)

    def admissible(self, rho: dict) -> bool:
        lo, hi = self._bounds
        r = [rho[k] for k in self.names]
        if not all(lo < v < hi for v in r):
            return False
        return flow_system_is_invertible(*r, self.eig_min, self.eig_max)

    def bounds(self, name: str) -> tuple[float, float]:
        return self._bounds

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        U = self._lu.solve(
            [-rho[k] for k in self.names], _stack_periods(X, self.Nf, self.T)
        )
        return _unstack_periods(U, self.Nf, self.T)

    def init(self, rng: np.random.Generator) -> dict:
        lo = 0.0 if self.positive else -0.1
        return {
            "rho_d": float(rng.uniform(lo, 0.1)),
            "rho_o": float(rng.uniform(lo, 0.1)),
            "rho_w": float(rng.uniform(0.0 if self.positive else -0.05, 0.05)),
        }
