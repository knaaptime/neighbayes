"""Spatial filters ``U = (I_T ⊗ A(ρ))⁻¹X`` for the count panel kernel.

Each filter knows its ρ names, their box bounds, the admissible region, and how
to solve the per-period system for a time-first stacked ``(N·T, k)`` right-hand
side (``N`` groups per period).  One factorization of ``A`` covers all periods.
:meth:`center` tells a filter where the next solves with one design will be, so
that :class:`SARFilter` can expand ``U`` about it rather than factor ``A`` at
every candidate of a ρ slice.

A filter whose group effects enter inside it also gives the per-period ``A`` at
ρ (:meth:`effect_operator`), ``AᵀA`` with its log-determinant when the solve's
factorization already holds it (:meth:`effect_gram`), and a sparsity pattern
covering ``AᵀA`` at every ρ (:meth:`effect_pattern`); see
:class:`~neighbayes.samplers._utils._group_effects.SARGroupProjector`.
:class:`NoFilter` returns ``None``: with ``A = I`` inside and outside
coincide.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..._sparse_lu import CachedSparseSolver
from .._utils._sparse_solve import make_sar_solver
from ..negbin_reduced._core import _build_krylov_basis, _eval_U_from_basis

#: A basis is kept while ρ stays this close to its center.
_REUSE_RADIUS = 0.15


def _stack(X: np.ndarray, N: int, T: int) -> np.ndarray:
    """``(N·T, k)`` time-first → ``(N, T·k)``: one RHS block per period."""
    k = X.shape[1]
    return X.reshape(T, N, k).transpose(1, 0, 2).reshape(N, T * k)


def _unstack(U: np.ndarray, N: int, T: int) -> np.ndarray:
    k = U.shape[1] // T
    return U.reshape(N, T, k).transpose(1, 0, 2).reshape(T * N, k)


class NoFilter:
    """``A = I``: the aspatial model (ρ fixed at zero)."""

    names: tuple[str, ...] = ()

    def admissible(self, rho: dict) -> bool:
        return True

    def bounds(self, name: str) -> tuple[float, float]:
        raise KeyError(name)

    def center(self, rho: dict, X: np.ndarray) -> None:
        pass

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        return X

    def effect_operator(self, rho: dict) -> None:
        return None

    def init(self, rng: np.random.Generator) -> dict:
        return {}


def _gram_pattern(*Ws: sp.spmatrix) -> sp.csc_matrix:
    """A matrix with the pattern of ``AᵀA`` for every ``A = I − Σ ρ_k W_k``.

    Built from ``I + Σ |W_k|`` so that no entry cancels for want of a sign.
    """
    n = Ws[0].shape[0]
    B = sp.eye(n, format="csc") + sum(abs(sp.csc_matrix(W)) for W in Ws)
    return (B.T @ B).tocsc()


class SARFilter:
    """Place-based ``A = I_N − ρW``.

    After :meth:`center`, a solve for the same design within ``krylov_dmax`` of the
    center, and inside the series' own radius, is a polynomial in ρ
    (:class:`~neighbayes.samplers.negbin_reduced._core.ReducedKrylovBasis`); any
    other factors ``A``.  ``krylov_degree = 0`` always factors.
    """

    names = ("rho",)

    def __init__(
        self,
        W: sp.spmatrix,
        T: int,
        lower: float,
        upper: float,
        *,
        krylov_degree: int = 12,
        krylov_dmax: float = 0.4,
    ):
        self.W_csc = sp.csc_matrix(W, dtype=np.float64)
        self.N = self.W_csc.shape[0]
        self.T = int(T)
        self._bounds = (float(lower), float(upper))
        self._solver = make_sar_solver(self.W_csc)
        self._degree, self._dmax = int(krylov_degree), float(krylov_dmax)
        self._design = self._basis = None
        self._gram_parts = None

    def admissible(self, rho: dict) -> bool:
        lo, hi = self._bounds
        return lo < rho["rho"] < hi

    def bounds(self, name: str) -> tuple[float, float]:
        return self._bounds

    def center(self, rho: dict, X: np.ndarray) -> None:
        """Expand ``U`` for ``X`` about ``rho``; a no-op near the last center."""
        if self._degree == 0:
            return
        r = float(rho["rho"])
        if self._design is not X or abs(r - self._basis.rho_basis) >= min(
            _REUSE_RADIUS, self._basis.safe_dmax
        ):
            self._basis = _build_krylov_basis(
                r, _stack(X, self.N, self.T), self.W_csc, self._solver, self._degree
            )
            self._design = X

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        r = float(rho["rho"])
        if self._design is X:
            step = r - self._basis.rho_basis
            if abs(step) <= min(self._dmax, self._basis.safe_dmax):
                return _unstack(_eval_U_from_basis(self._basis, step), self.N, self.T)
        U = self._solver.factorize(r).solve(_stack(X, self.N, self.T))
        return _unstack(U, self.N, self.T)

    def effect_operator(self, rho: dict) -> sp.csc_matrix:
        """``A = I − ρW``, which the group effects pass through."""
        return (sp.eye(self.N, format="csc") - float(rho["rho"]) * self.W_csc).tocsc()

    def effect_gram(self, rho: dict):
        """``(AᵀA, log|AᵀA|)`` at ρ, the log-determinant ``2 log|A|`` from the
        factorization :meth:`solve` holds (refactored only for a new ρ)."""
        r = float(rho["rho"])
        if self._gram_parts is None:
            self._gram_parts = (
                sp.eye(self.N, format="csc"),
                (self.W_csc + self.W_csc.T).tocsc(),
                (self.W_csc.T @ self.W_csc).tocsc(),
            )
        eye, W_sym, WtW = self._gram_parts
        gram = (eye - r * W_sym + r * r * WtW).tocsc()
        return gram, 2.0 * self._solver.factorize(r).logdet()

    def effect_pattern(self) -> sp.csc_matrix:
        return _gram_pattern(self.W_csc)

    def init(self, rng: np.random.Generator) -> dict:
        return {"rho": float(rng.uniform(-0.1, 0.1))}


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
        from ..negbin_reduced._flow import real_spectrum_bounds

        self.eig_min, self.eig_max = real_spectrum_bounds(W)
        self._lu = CachedSparseSolver([Wd, Wo, Ww], self.Nf)

    def admissible(self, rho: dict) -> bool:
        from ..negbin_reduced._flow import flow_system_is_invertible

        lo, hi = self._bounds
        r = [rho[k] for k in self.names]
        if not all(lo < v < hi for v in r):
            return False
        return flow_system_is_invertible(*r, self.eig_min, self.eig_max)

    def bounds(self, name: str) -> tuple[float, float]:
        return self._bounds

    def center(self, rho: dict, X: np.ndarray) -> None:
        pass

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        U = self._lu.solve([-rho[k] for k in self.names], _stack(X, self.Nf, self.T))
        return _unstack(U, self.Nf, self.T)

    def effect_operator(self, rho: dict) -> sp.csc_matrix:
        """``A = I − ρ_d W_d − ρ_o W_o − ρ_w W_w``, which the pair effects pass through."""
        lag = sum(rho[k] * W for k, W in zip(self.names, (self.Wd, self.Wo, self.Ww)))
        return (sp.eye(self.Nf) - lag).tocsc()

    def effect_gram(self, rho: dict):
        """``(AᵀA, log|AᵀA|)`` at ρ, the log-determinant ``2 log|A|`` from the
        factorization :meth:`solve` holds."""
        A = self.effect_operator(rho)
        self._lu.factorize([-rho[k] for k in self.names])
        return (A.T @ A).tocsc(), 2.0 * self._lu.logdet()

    def effect_pattern(self) -> sp.csc_matrix:
        return _gram_pattern(self.Wd, self.Wo, self.Ww)

    def init(self, rng: np.random.Generator) -> dict:
        lo = 0.0 if self.positive else -0.1
        return {
            "rho_d": float(rng.uniform(lo, 0.1)),
            "rho_o": float(rng.uniform(lo, 0.1)),
            "rho_w": float(rng.uniform(0.0 if self.positive else -0.05, 0.05)),
        }
