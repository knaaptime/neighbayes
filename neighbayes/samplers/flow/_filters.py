r"""Spatial filters ``U = (I_T ⊗ A(ρ))⁻¹X`` of the count flows.

A filter knows its spatial parameters' names and solves for a time-first stacked
``(N·T, k)`` design, ``N`` rows per period:

* ``bounds(rho, name)``, the interval ``name`` may take with the others at ``rho``:
  the prior's, and the values where ``A`` is stable;
* ``solve(rho, X)`` at one ``ρ``;
* ``path(rho, name, X)``, the function ``v ↦ U`` with ``name`` moved to ``v`` and
  the other parameters held at ``rho``.  A slice evaluates it at many ``v``, so
  it does once whatever does not depend on ``v``;
* ``named(rho)``, every spatial parameter a model reports.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..._sparse_lu import CachedSparseSolver
from .._utils._slice import start_inside
from .._utils._sparse_solve import make_sar_solver

#: Terms of :meth:`FlowUnrestrictedFilter.path`'s series after the first, and
#: the largest step from its center the series is used at.  Farther values take
#: a direct solve, so a wide step, with the terms to keep it accurate, keeps
#: those rare.
SERIES_DEGREE = 12
SERIES_MAX_STEP = 0.4


def _series_radius(V: list) -> float:
    r"""How far from its center the series with coefficients ``V`` is safe to use.

    Its radius of convergence is :math:`1/\limsup_j \|V_j\|^{1/j}`
    (Cauchy–Hadamard), so the coefficients reveal it.  This takes 0.6 of the least
    :math:`(\|V_0\|/\|V_j\|)^{1/j}`.  Ratios of consecutive norms, the other
    test, swing between 0.1 and 1.9 within one series.
    """
    size, *rest = [max(float(np.linalg.norm(v)), 1e-300) for v in V]
    return 0.6 * min((size / r) ** (1.0 / j) for j, r in enumerate(rest, 1))


class FlowSeparableFilter:
    """The separable flow filter ``A = L_o ⊗ L_d``, ``L_k = I − ρ_k W``.

    ``ρ_w = −ρ_d ρ_o``.  Every solve is ``n × n``, along the destination or the
    origin axis of the ``(T, n, n, k)`` design.
    """

    names = ("rho_d", "rho_o")

    def __init__(self, W: sp.spmatrix, T: int, lower: float, upper: float):
        self.n, self.T = W.shape[0], int(T)
        self._bounds = (float(lower), float(upper))
        self._solvers = {name: make_sar_solver(W) for name in self.names}

    def bounds(self, rho: dict, name: str) -> tuple[float, float]:
        return self._bounds

    def _solve_axis(self, name: str, v: float, B: np.ndarray) -> np.ndarray:
        """``L_k(v)⁻¹`` along ``name``'s axis of a ``(T, n, n, k)`` array."""
        axis = 2 if name == "rho_d" else 1
        M = np.moveaxis(B, axis, 0)
        U = self._solvers[name].factorize(v).solve(M.reshape(self.n, -1))
        return np.moveaxis(U.reshape(M.shape), 0, axis)

    def path(self, rho: dict, name: str, X: np.ndarray):
        (other,) = (k for k in self.names if k != name)
        half = X.reshape(self.T, self.n, self.n, -1)
        half = self._solve_axis(other, rho[other], half)
        return lambda v: self._solve_axis(name, v, half).reshape(X.shape)

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        return self.path(rho, "rho_d", X)(rho["rho_d"])

    def init(self, rng: np.random.Generator) -> dict:
        return {
            name: start_inside(rng.uniform(-0.1, 0.1), *self._bounds)
            for name in self.names
        }

    def named(self, rho: dict) -> dict:
        return rho | {"rho_w": -rho["rho_d"] * rho["rho_o"]}


class FlowUnrestrictedFilter:
    """The unrestricted flow filter ``A = I − ρ_d W_d − ρ_o W_o − ρ_w W_w``."""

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
        self.lags = dict(zip(self.names, (Wd, Wo, Ww)))
        self.Nf = Wd.shape[0]
        self.T = int(T)
        self.positive = bool(positive)
        self.prior_bounds = (max(lower, 0.0) if positive else lower, upper)
        self.corners = spectrum_corners(W)
        stable_start(*self.prior_bounds, self.corners)  # raises if there is none
        self._lu = CachedSparseSolver([Wd, Wo, Ww], self.Nf)

    def bounds(self, rho: dict, name: str) -> tuple[float, float]:
        at = np.array([rho[k] for k in self.names])
        k = self.names.index(name)
        lower, upper = stable_interval(at, k, self.corners)
        return max(self.prior_bounds[0], lower), min(self.prior_bounds[1], upper)

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        """One factorization serves every period, and later calls at the same ``ρ``."""
        k, theta = X.shape[1], [-rho[name] for name in self.names]
        B = X.reshape(self.T, self.Nf, k).transpose(1, 0, 2).reshape(self.Nf, -1)
        U = self._lu.solve(theta, B)
        return U.reshape(self.Nf, self.T, k).transpose(1, 0, 2).reshape(X.shape)

    def path(self, rho: dict, name: str, X: np.ndarray):
        r"""``A`` is affine in each parameter, so with ``A_c`` the matrix at ``rho``

        .. math::
            (A_c - \delta W_k)^{-1}X = \sum_j \delta^j V_j, \qquad
            V_0 = A_c^{-1}X, \quad V_{j+1} = A_c^{-1}W_kV_j,

        and one factorization serves every ``v`` near ``rho``.  Within its radius
        of convergence the series is accurate; beyond, ``v`` takes its own.
        A panel solves for each ``v``, its right-hand side being wide enough
        that the series' solves cost more than the factorizations they save.
        """
        rho = dict(rho)

        def direct(v):
            return self.solve(rho | {name: v}, X)

        if self.T > 1:
            return direct
        V = [self.solve(rho, X)]
        for _ in range(SERIES_DEGREE):
            V.append(self.solve(rho, self.lags[name] @ V[-1]))
        radius = min(SERIES_MAX_STEP, _series_radius(V))

        def at(v):
            step = v - rho[name]
            if abs(step) > radius:
                return direct(v)
            U = V[-1]
            for term in reversed(V[:-1]):
                U = term + step * U
            return U

        return at

    def init(self, rng: np.random.Generator) -> dict:
        lo = 0.0 if self.positive else -1.0
        start = np.array([rng.uniform(lo * w, w) for w in (0.1, 0.1, 0.05)])
        # 0 is stable and the region is convex, so an unstable start shrinks to it.
        start /= max(1.0, 2.0 * (self.corners @ start).max())
        start = start_inside(start, *self.prior_bounds)
        return dict(zip(self.names, start.tolist()))

    def named(self, rho: dict) -> dict:
        return rho


def real_spectrum_bounds(W) -> tuple[float, float]:
    """``(λ_min, λ_max)``: the extreme real parts of ``W``'s eigenvalues.

    ``eigsh`` assumes a symmetric matrix and misreads a row-standardized
    ``W``, which is not one: it put λ_max at 1.0101 on a 6 × 6 rook grid,
    where it is exactly 1, and λ_min at −0.61 on a 4-nearest-neighbor graph,
    where it is −0.56.  Small ``W`` is decomposed densely; larger ``W`` goes to
    ARPACK's non-symmetric driver, and if that does not converge, to the
    Gershgorin bound ``±max_i Σ_j |W_ij|``, which is valid but loose.
    """
    W = sp.csc_matrix(W, dtype=np.float64)
    if W.shape[0] <= 256:
        real = np.linalg.eigvals(W.toarray()).real
        return float(real.min()), float(real.max())
    try:
        hi = sp.linalg.eigs(W, k=1, which="LR", return_eigenvectors=False)
        lo = sp.linalg.eigs(W, k=1, which="SR", return_eigenvectors=False)
    except sp.linalg.ArpackNoConvergence:
        radius = float(abs(W).sum(axis=1).max())
        return -radius, radius
    return float(lo.real[0]), float(hi.real[0])


#: The least eigenvalue of a stable unrestricted system.
STABILITY_MARGIN = 1e-3


def spectrum_corners(W) -> np.ndarray:
    r"""The ``(4, 3)`` coefficients ``c`` of the unrestricted system's extreme eigenvalues.

    For ``W`` with real eigenvalues ``λ`` those of ``I − ρ_d W_d − ρ_o W_o −
    ρ_w W_w`` are

    .. math::
        1 - \rho_d \lambda_b - \rho_o \lambda_a - \rho_w \lambda_a \lambda_b .

    This is bilinear in :math:`(\lambda_a, \lambda_b)`, so over the square
    :math:`[\lambda_{\min}, \lambda_{\max}]^2` its least value is at a corner:
    ``1 − c·ρ`` for one of the rows returned.  The system is stable when all four
    exceed :data:`STABILITY_MARGIN`.  The rule ``|ρ_d| + |ρ_o| + |ρ_w| < 1`` is
    sufficient and far from necessary: it rejects ``(0.487, 0.391, −0.122)``, the
    profile MLE of a well-behaved synthetic flow data set, where the least
    eigenvalue is 0.244.
    """
    ends = real_spectrum_bounds(W)
    return np.array([(b, a, a * b) for a in ends for b in ends])


def stable_start(lower, upper, corners, interior: bool = False) -> np.ndarray:
    """The point nearest 0, and so the most stable, with all three parameters in
    ``[lower, upper]``; ``interior`` moves it toward the middle as far as is stable."""

    def stable(rho):
        return (corners @ rho).max() < 1.0 - STABILITY_MARGIN

    start = np.full(3, min(max(0.0, lower), upper))
    if lower > upper or not stable(start):
        raise ValueError(
            "The unrestricted flow filter is stable nowhere with every spatial "
            f"parameter between {lower:g} and {upper:g}."
        )
    step = 0.5 * (lower + upper) - start if interior else np.zeros(3)
    while not stable(start + step):
        step = 0.5 * step
    return start + step


def stable_interval(rho, k: int, corners, xp=np):
    """The interval of ``rho[k]`` in which the unrestricted system is stable, the
    other two parameters held (``xp`` is ``numpy`` or ``jax.numpy``)."""
    c = corners[:, k]
    room = 1.0 - STABILITY_MARGIN - (corners @ rho - c * rho[k])
    limit = room / xp.where(c == 0.0, 1.0, c)
    return (
        xp.max(xp.where(c < 0.0, limit, -xp.inf)),
        xp.min(xp.where(c > 0.0, limit, xp.inf)),
    )
