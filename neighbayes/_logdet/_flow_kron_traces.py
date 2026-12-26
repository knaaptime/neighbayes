r"""Exact unrestricted flow log-determinant from ``n × n`` trace moments.

The unrestricted flow system is ``A = I_N − ρ_d(I⊗W) − ρ_o(W⊗I) − ρ_w(W⊗W)``,
``N = n²``.  The three Kronecker terms commute, so for any polynomial basis
``{φ_p}``

.. math::

    \log|A| = \sum_{i,j} f(\lambda_i, \lambda_j) \approx
        \sum_{p,q} a_{pq}\,\operatorname{tr}\varphi_p(W)\,\operatorname{tr}\varphi_q(W),
    \qquad f(x, y) = \log(1 - \rho_o x - \rho_d y - \rho_w x y),

where ``a_pq`` are the coefficients of ``f`` in that basis and ``tr φ_p(W)`` are
**n × n** traces.  The traces depend on ``W`` alone, so they are computed once,
exactly, and every evaluation afterwards costs a 2-D transform of size
``(P+1)²`` — independent of ``n``, with nothing ``N``-sized anywhere.  The three
gradients ``∂ log|A| / ∂ρ_k`` are the same contraction applied to ``∂f/∂ρ_k``.

This differs from the old ``"traces"`` method, which estimated moments of the
``N × N`` operator stochastically and amplified that noise through the
multinomial coefficients.  Here the Kronecker structure factors every moment into
a product of exact ``n × n`` traces, so there is no noise to amplify.

Two bases:

* ``"chebyshev"`` (undirected W, real spectrum).  With ``w`` a bound on the
  spectral radius, ``τ_p = tr T_p(W/w)`` and ``a_pq`` from a 2-D DCT of ``f`` on
  a Chebyshev grid.  Convergence is geometric and survives the stability wall:
  roughly ``exp(−P·√(2(1−r)))`` for ``r = |ρ_d|+|ρ_o|+|ρ_w|``.  This is the
  stochastic-Chebyshev idea (:mod:`._cheb_stochastic`) with exact moments.
* ``"taylor"`` (any W, including directed with a complex spectrum inside the
  disc of radius ``w``).  ``t_p = tr W^p`` and ``a_pq`` from the power series of
  ``log(1 − u)``; the error decays only like ``r^P``, so it is slow near ``r = 1``
  and diverges past it, where ``A`` may still be stable.  There the sum over
  ``(λ_i, λ_j)`` is taken as it stands, on the eigenvalues of ``W``.

The moments are computed with a column-block recursion, ``O(P · nnz(W) · n)``
work and ``O(n · block)`` memory; they are extended on demand.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.fft import dctn

__all__ = ["FlowKronTraceLogdet"]

#: bytes allowed for one column block of the trace recursion
_BLOCK_BYTES = 256 * 1024 * 1024


#: The Chebyshev order ladder's first rung.
_CHEB_MIN_ORDER = 16

#: The most terms a Taylor evaluation takes, however many regions there are.
_TAYLOR_MAX_ORDER = 1024


def _least(rd, ro, rw, lo, hi) -> float:
    """The least eigenvalue of ``A`` over a spectrum of ``W`` in ``[lo, hi]``: ``f``'s
    argument is bilinear, so it is at a corner."""
    ends = (lo, hi)
    return min(1.0 - ro * x - rd * y - rw * x * y for x in ends for y in ends)


class FlowKronTraceLogdet:
    """``log|A(ρ)|`` and its gradient for the unrestricted flow filter, exactly.

    Parameters
    ----------
    W : sparse matrix or array
        The ``n × n`` spatial weights.
    basis : {"auto", "chebyshev", "taylor"}, default "auto"
        ``"auto"`` picks Chebyshev when ``W`` is D-symmetrizable (undirected, so
        its spectrum is real) and Taylor otherwise.
    tol : float, default 1e-13
        Relative size of the neglected coefficient tail.
    max_order : int, default 4096
        Largest Chebyshev order used; beyond it an evaluation raises.
    init_order : int, default 64
        Moments computed up front (extended on demand).

    Calling the instance with ``(rho_d, rho_o, rho_w)`` returns
    ``(value, grad)`` with ``grad`` ordered ``(d, o, w)``, the contract of
    :class:`~neighbayes.samplers.flow._gaussian.FlowResolventTarget`.
    """

    def __init__(
        self,
        W,
        basis: str = "auto",
        tol: float = 1e-13,
        max_order: int = 4096,
        init_order: int = 64,
    ):
        self.W = sp.csr_matrix(W, dtype=np.float64)
        self.n = self.W.shape[0]
        self.w = float(abs(self.W).sum(axis=1).max()) if self.W.nnz else 1.0
        if basis == "auto":
            from ._config import _is_symmetric_W

            basis = "chebyshev" if _is_symmetric_W(self.W) else "taylor"
        if basis not in ("chebyshev", "taylor"):
            raise ValueError(
                f"basis must be 'auto', 'chebyshev' or 'taylor', got {basis!r}"
            )
        self.basis = basis
        # Spectrum of W as λ = c + h·ξ, ξ ∈ [−1, 1] (Chebyshev) or |ξ| ≤ 1 (Taylor).
        if basis == "chebyshev":
            self.c, self.h = self._real_spectral_interval()
        else:
            self.c, self.h = 0.0, self.w
        self.tol = float(tol)
        self.max_order = int(max_order)
        self._eigenvalues = None
        self._moments = np.empty(0)
        self._ensure_moments(int(init_order) + 1)

    def _real_spectral_interval(self) -> tuple[float, float]:
        """Center and half-width of an interval bracketing W's real spectrum.

        W is D-symmetrizable, so it is similar to a symmetric S.  Lanczos Ritz
        values sit inside the spectrum, so each end is pushed outward by its
        residual norm (a rigorous bound for symmetric S) plus a small margin.
        """
        import scipy.sparse.linalg as spla

        from ._chol_cheb import _d_symmetrize

        S = sp.csr_matrix(_d_symmetrize(self.W))
        n = S.shape[0]
        if n <= 64:
            ev = np.linalg.eigvalsh(S.toarray())
            lo, hi = float(ev[0]), float(ev[-1])
            pad = 1e-9 * max(1.0, abs(lo), abs(hi))
            lo, hi = lo - pad, hi + pad
        else:
            ends = []
            # A fixed start keeps the interval, and so every value, reproducible.
            v0 = np.random.default_rng(0).standard_normal(n)
            for which in ("SA", "LA"):
                val, vec = spla.eigsh(S, k=1, which=which, tol=1e-10, v0=v0)
                resid = float(np.linalg.norm(S @ vec[:, 0] - val[0] * vec[:, 0]))
                ends.append((float(val[0]), resid))
            (lo, r_lo), (hi, r_hi) = ends
            margin = 1e-8 * max(1.0, abs(lo), abs(hi))
            lo, hi = lo - r_lo - margin, hi + r_hi + margin
        # Never wider than the max-row-sum bound, which is also rigorous.
        lo, hi = max(lo, -self.w), min(hi, self.w)
        return 0.5 * (lo + hi), 0.5 * (hi - lo)

    # -- moments -----------------------------------------------------------
    def _ensure_moments(self, P: int) -> None:
        """Exact ``tr φ_p(W)`` for ``p = 0..P`` (recomputed at a larger size)."""
        if P < self._moments.size:
            return
        P = max(P, 2 * max(self._moments.size - 1, 1))
        n = self.n
        # ξ-operator (W − cI)/h: spectrum inside [−1, 1] (or the unit disc).
        A = (self.W - self.c * sp.eye(n, format="csr")) / self.h
        m = np.zeros(P + 1)
        m[0] = n
        block = max(1, min(n, _BLOCK_BYTES // (16 * n)))
        cheb = self.basis == "chebyshev"
        for a in range(0, n, block):
            b = min(n, a + block)
            rows = np.arange(a, b)
            cols = np.arange(b - a)
            Z_prev = np.zeros((n, b - a))
            Z_prev[rows, cols] = 1.0
            Z = A @ Z_prev  # φ_1 = T_1 = x for both bases (scaled)
            m[1] += Z[rows, cols].sum()
            for p in range(2, P + 1):
                if cheb:
                    Z, Z_prev = 2.0 * (A @ Z) - Z_prev, Z
                else:
                    Z = A @ Z
                m[p] += Z[rows, cols].sum()
        self._moments = m

    # -- coefficients ------------------------------------------------------
    def _cheb_coeffs(self, rd, ro, rw, P):
        """2-D Chebyshev coefficients of ``f`` and ``∂f/∂ρ_{d,o,w}`` (order P)."""
        M = P + 1
        x = np.cos(np.pi * (np.arange(M) + 0.5) / M)
        X, Y = np.meshgrid(
            x, x, indexing="ij"
        )  # X ↔ origin eigenvalue, Y ↔ destination
        lx, ly = self.c + self.h * X, self.c + self.h * Y
        g = 1.0 - ro * lx - rd * ly - rw * lx * ly
        if np.any(g <= 0.0):
            raise ValueError("flow parameters outside the stability region of W")
        vals = np.stack([np.log(g), -ly / g, -lx / g, -(lx * ly) / g])
        c = dctn(vals, type=2, axes=(1, 2)) / (M * M)
        c[:, 0, :] *= 0.5
        c[:, :, 0] *= 0.5
        return c  # (4, M, M): value, d, o, w

    def _taylor_coeffs(self, rd, ro, rw, P):
        """Power-series coefficients of ``f`` and its partials in (x/w, y/w)."""
        w = self.w
        a_o, a_d, a_w = ro * w, rd * w, rw * w * w  # coefficients on scaled variables
        K = P + 1
        C = np.zeros((K + 1, K + 1))  # of 1/(1 − a_o x − a_d y − a_w xy)
        C[0, 0] = 1.0
        idx = np.arange(K + 1)
        for k in range(1, 2 * K + 1):
            p = idx[(idx <= k) & (k - idx <= K)]
            q = k - p
            v = np.zeros(p.size)
            m = p > 0
            v[m] += a_o * C[p[m] - 1, q[m]]
            m = q > 0
            v[m] += a_d * C[p[m], q[m] - 1]
            m = (p > 0) & (q > 0)
            v[m] += a_w * C[p[m] - 1, q[m] - 1]
            C[p, q] = v
        D = np.zeros(
            (K, K)
        )  # of log(1 − …):  p·D_pq = −(a_o C_{p−1,q} + a_w C_{p−1,q−1})
        Cq1 = np.zeros((P, K))
        Cq1[:, 1:] = C[:P, :P]
        D[1:, :] = -(a_o * C[:P, :K] + a_w * Cq1) / np.arange(1, K)[:, None]
        D[0, 1:] = -(a_d * C[0, :P]) / np.arange(1, K)
        # ∂f/∂ρ_o = −λ_x/g → coefficient (p, q) is −w·C_{p−1,q}; similarly for d, w.
        Gd = np.zeros((K, K))
        Go = np.zeros((K, K))
        Gw = np.zeros((K, K))
        Go[1:, :] = -w * C[:P, :K]
        Gd[:, 1:] = -w * C[:K, :P]
        Gw[1:, 1:] = -w * w * C[:P, :P]
        return np.stack([D, Gd, Go, Gw])

    def _from_eigenvalues(self, rd, ro, rw):
        """The value and gradient as sums over pairs of ``W``'s eigenvalues.

        They are computed once, on first need; an evaluation then costs ``n²``.
        """
        if self._eigenvalues is None:
            self._eigenvalues = np.linalg.eigvals(self.W.toarray())
        lam = self._eigenvalues
        if _least(rd, ro, rw, lam.real.min(), lam.real.max()) <= 0.0:
            raise ValueError("flow parameters outside the stability region of W")
        g = 1.0 - ro * lam[:, None] - (rd + rw * lam[:, None]) * lam
        R = 1.0 / g
        R_lam = R @ lam
        grad = -np.array([R_lam.sum(), lam @ R.sum(axis=1), lam @ R_lam]).real
        return float(np.log(np.abs(g)).sum()), grad

    # -- evaluation --------------------------------------------------------
    def taylor_order(self, rho_d, rho_o, rho_w) -> float:
        """The Taylor order an evaluation at ``ρ`` needs, ``inf`` outside its region."""
        r = (abs(rho_d) + abs(rho_o)) * self.w + abs(rho_w) * self.w**2
        if r >= 1.0:
            return np.inf
        if r == 0.0:
            return 1
        return int(np.ceil(np.log(self.tol * (1.0 - r)) / np.log(r)))

    def _start_order(self, rd, ro, rw) -> int:
        """The Chebyshev order an evaluation at ``ρ`` starts its search from.

        A function of ``ρ`` alone, so the order an evaluation converges at, and
        the value it returns, never depend on what was evaluated before.  It is
        the largest order of the ladder ``16·2^k`` within what ``log(1 − s ξ)``
        needs on ``[−1, 1]``, ``log(1/tol) / log R`` with ``R = 1/s + √(1/s² −
        1)`` its Bernstein ellipse, ``s = 1 − g_min / g(0)`` the dip of ``g``
        over the box.  On rook lattices it never started above the order an
        evaluation converged at, and usually at it or one rung below.
        """
        c, h = self.c, self.h
        g0 = 1.0 - ro * c - rd * c - rw * c * c
        g_min = _least(rd, ro, rw, c - h, c + h)
        P = _CHEB_MIN_ORDER
        if g_min <= 0.0 or g0 <= g_min:
            return P
        s = 1.0 - g_min / g0
        need = np.log(1.0 / self.tol) / np.log(1.0 / s + np.sqrt(1.0 / s**2 - 1.0))
        while 2 * P <= min(need, self.max_order):
            P *= 2
        return P

    def _tail(self, c, P):
        """Largest coefficient in the last two rows/columns, relative to the largest.

        Normalized over all four expansions (value and gradients): at ρ = 0 the
        value's expansion is identically zero while the gradients' are not.
        """
        head = np.abs(c).max()
        k = max(0, P - 1)
        edge = max(np.abs(c[:, k:, :]).max(), np.abs(c[:, :, k:]).max())
        return edge / max(head, 1e-300)

    def __call__(self, rho_d, rho_o, rho_w):
        rd, ro, rw = float(rho_d), float(rho_o), float(rho_w)
        if self.basis == "taylor":
            P = self.taylor_order(rd, ro, rw)
            # The eigenvalues cost as much as a series of n/4 terms at n = 1000,
            # and of fewer below.
            if P > min(self.n // 4, _TAYLOR_MAX_ORDER):
                return self._from_eigenvalues(rd, ro, rw)
            coeffs = self._taylor_coeffs(rd, ro, rw, P)
        else:
            P = self._start_order(rd, ro, rw)
            while True:
                coeffs = self._cheb_coeffs(rd, ro, rw, P)
                if self._tail(coeffs, P) < self.tol:
                    break
                if P >= self.max_order:
                    raise ValueError(
                        f"Chebyshev flow log-determinant did not converge by order "
                        f"{self.max_order}; the parameters are too close to the "
                        "stability wall."
                    )
                P = min(2 * P, self.max_order)
        self._ensure_moments(P + 2)
        # Taylor gradients use moments one order higher (∂f/∂ρ shifts the index).
        m = self._moments[: coeffs.shape[1]]
        out = np.einsum("kpq,p,q->k", coeffs, m, m)
        return float(out[0]), out[1:4].copy()
