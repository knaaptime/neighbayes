"""Conditional Gaussian kernel for out-of-sample prediction.

For the Gaussian cross-section family the joint distribution of ``y`` at
one posterior draw is :math:`N(\\mu, \\Lambda^{-1})` with precision

.. math::

    \\Lambda = (I - \\theta W)^{\\top} (I - \\theta W) / \\sigma^2
             = \\bigl(I - \\theta (W + W^{\\top}) + \\theta^2 W^{\\top} W\\bigr) / \\sigma^2,

where :math:`\\theta` is :math:`\\rho` for the lag models (SAR, SDM),
:math:`\\lambda` for the error models (SEM, SDEM), and zero for OLS and SLX.
Partitioning the units into observed :math:`S` and held-out :math:`O`, the
conditional is exact (Goulard, Laurent & Thomas-Agnan 2017, eq. 9):

.. math::

    y_O \\mid y_S \\sim N\\bigl(\\mu_O - \\Lambda_{OO}^{-1}\\Lambda_{OS}(y_S - \\mu_S),
    \\; \\Lambda_{OO}^{-1}\\bigr).

:math:`\\Lambda_{OS}` is nonzero only where :math:`W + W^{\\top} + W^{\\top}W`
links a held-out unit to an observed one, so the conditional needs the
``O`` rows of two fixed sparse matrices and one sparse Cholesky factor of
:math:`\\Lambda_{OO}` per draw.  The factor's sparsity pattern does not depend
on the draw, so its symbolic analysis is done once.

:class:`GaussianConditional` is shared by :func:`neighbayes.diagnostics.spatial_kfold`
(held-out log density) and model prediction (conditional means and draws).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

__all__ = ["GaussianConditional", "lag_trend"]


def _values_on_pattern(M: sp.spmatrix, pattern: sp.csc_matrix) -> np.ndarray:
    """``M``'s values at the positions of ``pattern`` (zeros where ``M`` has none).

    ``pattern`` must be CSC with sorted indices, and every structural entry of
    ``M`` must lie inside it.
    """
    n = pattern.shape[0]
    pcol = np.repeat(np.arange(pattern.shape[1]), np.diff(pattern.indptr))
    pkeys = pcol.astype(np.int64) * n + pattern.indices
    Mc = sp.coo_matrix(M)
    Mc.sum_duplicates()
    out = np.zeros(pattern.nnz, dtype=np.float64)
    if Mc.nnz == 0:
        return out
    mkeys = Mc.col.astype(np.int64) * n + Mc.row
    pos = np.searchsorted(pkeys, mkeys)
    pos = np.minimum(pos, pkeys.size - 1)
    if np.any(pkeys[pos] != mkeys):
        raise ValueError("matrix has entries outside the pattern")
    out[pos] = Mc.data
    return out


class GaussianConditional:
    """The conditional :math:`y_O \\mid y_S` of a Gaussian spatial model.

    Build once per weights matrix and held-out set, then call
    :meth:`update` for each posterior draw before using :meth:`mean`,
    :meth:`logpdf` or :meth:`sample`.

    Parameters
    ----------
    W : scipy.sparse matrix or None
        Weights over all ``n`` units, observed and held out.  ``None`` gives
        the independent-errors case (OLS, SLX), where the conditional is the
        marginal :math:`N(\\mu_O, \\sigma^2 I)`.
    oos_idx : array of int
        Indices of the held-out units :math:`O`; every other unit is
        conditioned on.  Outputs follow this order.
    n : int
        Number of units.
    """

    def __init__(self, W: Optional[sp.spmatrix], oos_idx: np.ndarray, n: int):
        oos_idx = np.asarray(oos_idx, dtype=np.int64).ravel()
        if oos_idx.size == 0:
            raise ValueError("oos_idx is empty.")
        if np.unique(oos_idx).size != oos_idx.size:
            raise ValueError("oos_idx contains duplicates.")
        if oos_idx.min() < 0 or oos_idx.max() >= n:
            raise ValueError(f"oos_idx out of range for n={n}.")
        in_sample = np.ones(n, dtype=bool)
        in_sample[oos_idx] = False
        self.n = int(n)
        self.oos_idx = oos_idx
        self.obs_idx = np.flatnonzero(in_sample)
        self.n_oos = oos_idx.size
        self._theta = None
        self._sigma = None
        self._factor = None

        if W is None:
            return
        W = sp.csr_matrix(W, dtype=np.float64)
        if W.shape != (n, n):
            raise ValueError(f"W has shape {W.shape}, expected ({n}, {n}).")
        W.eliminate_zeros()
        O, S = self.oos_idx, self.obs_idx
        W_colO_T = sp.csr_matrix(W[:, O].T)  # (n_O, n): rows O of Wᵀ
        B1 = (W[O, :] + W_colO_T).tocsc()  # rows O of W + Wᵀ
        B2 = (W_colO_T @ W).tocsc()  # rows O of WᵀW
        self._B1_OS = B1[:, S].tocsr()
        self._B2_OS = B2[:, S].tocsr()
        # Full O rows, for the batched means: Wᵀ for (I - θW)ᵀZβ, and
        # W + Wᵀ and WᵀW for ΛZβ.
        self._WT_O = W_colO_T
        self._B1_O = B1.tocsr()
        self._B2_O = B2.tocsr()
        B1_OO = B1[:, O]
        B2_OO = B2[:, O]

        # Structural pattern of Λ_OO from |W|, so no cancellation (negative
        # weights, or θ = 0 at some draw) can drop an entry from the analysis.
        A = abs(W)
        A_colO_T = sp.csr_matrix(A[:, O].T)
        struct = (
            sp.identity(self.n_oos, format="csc")
            + (A[O, :] + A_colO_T)[:, O]
            + (A_colO_T @ A)[:, O]
        ).tocsc()
        struct.sum_duplicates()
        struct.sort_indices()
        self._indptr = struct.indptr.copy()
        self._indices = struct.indices.copy()
        self._e = _values_on_pattern(sp.identity(self.n_oos), struct)
        self._b1 = _values_on_pattern(B1_OO, struct)
        self._b2 = _values_on_pattern(B2_OO, struct)
        # No held-out unit linked to another: Λ_OO is diagonal, and the
        # pattern's values are its diagonal in index order.
        self._oo_diagonal = struct.nnz == self.n_oos

        # Analyze at a θ inside the stable region: ρ(W) ≤ min(‖W‖₁, ‖W‖∞), so
        # I - t W is nonsingular and its Gram block is SPD.
        radius = min(
            float(np.abs(W).sum(axis=0).max()), float(np.abs(W).sum(axis=1).max())
        )
        t = 0.5 / radius if radius > 0 else 0.5
        from .samplers._utils._spatial_normal import CholmodFactor

        self._factor = CholmodFactor(
            self._on_pattern(self._e - t * self._b1 + t * t * self._b2)
        )

    @property
    def is_iid(self) -> bool:
        """True when the errors are independent (no ``W``)."""
        return self._factor is None

    def _on_pattern(self, data: np.ndarray) -> sp.csc_matrix:
        return sp.csc_matrix(
            (data, self._indices, self._indptr), shape=(self.n_oos, self.n_oos)
        )

    def update(self, theta: float, sigma: float) -> None:
        """Set the draw: spatial parameter ``theta`` and error scale ``sigma``."""
        self._theta = float(theta)
        self._sigma = float(sigma)
        if self.is_iid:
            return
        s2 = self._sigma**2
        th = self._theta
        self._Lam_data = (self._e - th * self._b1 + th * th * self._b2) / s2
        self._factor.factorize(self._on_pattern(self._Lam_data))

    def _precision_OS_times(self, r_S: np.ndarray) -> np.ndarray:
        th, s2 = self._theta, self._sigma**2
        return (-th * (self._B1_OS @ r_S) + th * th * (self._B2_OS @ r_S)) / s2

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        from .samplers._utils._spatial_normal import NotPositiveDefiniteError

        try:
            return self._factor.solve(rhs)
        except NotPositiveDefiniteError as exc:
            raise np.linalg.LinAlgError(
                "The held-out precision block is not numerically positive "
                f"definite at theta={self._theta!r}, sigma={self._sigma!r}."
            ) from exc

    def mean(self, mu: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Conditional mean of ``y_O`` given the observed values.

        Parameters
        ----------
        mu : ndarray of shape (n,)
            Marginal mean at this draw.
        y : ndarray of shape (n,)
            Outcomes; entries at the held-out units are ignored.
        """
        mu_O = mu[self.oos_idx]
        if self.is_iid:
            return mu_O.copy()
        r_S = y[self.obs_idx] - mu[self.obs_idx]
        return mu_O - self._solve(self._precision_OS_times(r_S))

    def logpdf(self, y_O: np.ndarray, mean_O: np.ndarray) -> float:
        """Joint log density of ``y_O`` under the conditional at this draw."""
        d = y_O - mean_O
        k = self.n_oos
        if self.is_iid:
            s = self._sigma
            return float(
                -0.5 * np.sum((d / s) ** 2)
                - k * np.log(s)
                - 0.5 * k * np.log(2 * np.pi)
            )
        quad = float(d @ (self._on_pattern(self._Lam_data) @ d))
        logdet = float(self._factor.logdet())
        return 0.5 * logdet - 0.5 * k * np.log(2.0 * np.pi) - 0.5 * quad

    def sample(self, mean_O: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One draw of ``y_O`` from the conditional at this draw."""
        if self.is_iid:
            return mean_O + self._sigma * rng.standard_normal(self.n_oos)
        from .samplers._utils._spatial_normal import NotPositiveDefiniteError

        # CholmodFactor.sample draws N(Λ⁻¹ t, Λ⁻¹); t = 0 leaves the noise.
        try:
            return mean_O + self._factor.sample(np.zeros(self.n_oos), rng=rng)
        except NotPositiveDefiniteError as exc:
            raise np.linalg.LinAlgError(
                "The held-out precision block is not numerically positive "
                f"definite at theta={self._theta!r}, sigma={self._sigma!r}."
            ) from exc

    # ------------------------------------------------------------------
    # Many draws at once
    # ------------------------------------------------------------------

    def _oo_diag(self, theta: np.ndarray) -> np.ndarray:
        """``σ² diag(Λ_OO)`` per draw, ``(D, n_O)``; needs a diagonal ``Λ_OO``."""
        th = np.asarray(theta, dtype=np.float64)[:, None]
        return self._e[None, :] - th * self._b1[None, :] + th * th * self._b2[None, :]

    def batch_mean(
        self,
        kind: str,
        Z: np.ndarray,
        y: np.ndarray,
        beta: np.ndarray,
        theta: np.ndarray,
    ) -> np.ndarray:
        """Conditional means of ``y_O`` at many posterior draws.

        The conditional mean solves
        :math:`\\Lambda_{OO} m_O = [\\Lambda\\mu]_O - \\Lambda_{OS} y_S`, and
        :math:`\\Lambda\\mu` is local: :math:`(I - \\theta W)^{\\top} Z\\beta/\\sigma^2`
        for the lag models, whose :math:`\\mu = (I - \\theta W)^{-1} Z\\beta`,
        and :math:`\\Lambda Z\\beta` for the error models, whose
        :math:`\\mu = Z\\beta`.  No draw solves with :math:`I - \\theta W`, and
        :math:`\\sigma^2` cancels.  Every product with ``Z`` or ``y`` is formed
        once and applied to all draws; a draw then costs a factorization of
        :math:`\\Lambda_{OO}`, or nothing when it is diagonal.

        Parameters
        ----------
        kind : {"iid", "lag", "error"}
            OLS and SLX; SAR and SDM; SEM and SDEM.
        Z : ndarray of shape (n, p)
            Design over all units, lagged covariates included.
        y : ndarray of shape (n,)
            Outcomes; entries at the held-out units are ignored.
        beta : ndarray of shape (D, p)
            Coefficient draws.
        theta : ndarray of shape (D,)
            Spatial parameter draws; ignored for ``"iid"``.

        Returns
        -------
        ndarray of shape (D, n_O)

        Notes
        -----
        Without a diagonal :math:`\\Lambda_{OO}` this calls :meth:`update` per
        draw (with :math:`\\sigma = 1`), so call :meth:`update` again before
        :meth:`mean`, :meth:`logpdf` or :meth:`sample`.
        """
        O, S = self.oos_idx, self.obs_idx
        Z = np.asarray(Z, dtype=np.float64)
        B = np.asarray(beta, dtype=np.float64).T  # (p, D)
        R = Z[O] @ B  # (n_O, D)
        if self.is_iid:
            return np.ascontiguousarray(R.T)
        th = np.asarray(theta, dtype=np.float64)[None, :]
        y_S = np.asarray(y, dtype=np.float64)[S]
        R += th * (self._B1_OS @ y_S)[:, None] - th * th * (self._B2_OS @ y_S)[:, None]
        if kind == "lag":
            R -= th * ((self._WT_O @ Z) @ B)
        elif kind == "error":
            R += -th * ((self._B1_O @ Z) @ B) + th * th * ((self._B2_O @ Z) @ B)
        else:
            raise ValueError(f"kind must be 'iid', 'lag' or 'error', got {kind!r}.")
        if self._oo_diagonal:
            return np.ascontiguousarray(R.T / self._oo_diag(th[0]))
        out = np.empty((R.shape[1], self.n_oos))
        for j in range(R.shape[1]):
            self.update(th[0, j], 1.0)
            out[j] = self._solve(R[:, j])
        return out

    def batch_sample(
        self,
        mean: np.ndarray,
        theta: np.ndarray,
        sigma: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """One draw of ``y_O`` per row of ``mean`` (``(D, n_O)``), at each draw's parameters."""
        mean = np.asarray(mean, dtype=np.float64)
        sigma = np.asarray(sigma, dtype=np.float64)
        if self.is_iid:
            return mean + sigma[:, None] * rng.standard_normal(mean.shape)
        if self._oo_diagonal:
            sd = sigma[:, None] / np.sqrt(self._oo_diag(theta))
            return mean + sd * rng.standard_normal(mean.shape)
        out = np.empty_like(mean)
        for j in range(mean.shape[0]):
            self.update(theta[j], sigma[j])
            out[j] = self.sample(mean[j], rng)
        return out


def _barycentric(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Lagrange basis at ``t`` for Chebyshev points ``x`` of the second kind, ``(len(t), len(x))``."""
    w = (-1.0) ** np.arange(x.size)
    w[0] *= 0.5
    w[-1] *= 0.5
    d = t[:, None] - x[None, :]
    hit = d == 0.0
    d[hit] = 1.0
    c = w[None, :] / d
    L = c / c.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    L[rows] = hit[rows].astype(np.float64)
    return L


def lag_trend(
    W: sp.spmatrix,
    Z: np.ndarray,
    rows: np.ndarray,
    beta: np.ndarray,
    theta: np.ndarray,
    *,
    tol: float = 1e-11,
    exact_below: int = 32,
    max_nodes: int = 257,
) -> np.ndarray:
    """Rows ``rows`` of the lag models' marginal mean :math:`(I - \\theta W)^{-1} Z\\beta` at every draw.

    With at most ``exact_below`` distinct values of :math:`\\theta` the mean
    is solved at each.  Otherwise :math:`T(\\theta) = [(I - \\theta W)^{-1} Z]`
    restricted to ``rows`` is interpolated at Chebyshev points spanning the
    draws, doubling the points until the interpolant agrees with exact solves
    at the new points to ``tol`` relative to the largest entry, and each draw
    takes :math:`T(\\theta_d)\\beta_d`.  :math:`T` is analytic in
    :math:`\\theta` away from the reciprocals of :math:`W`'s eigenvalues, so a
    posterior's range of :math:`\\theta` needs a few dozen solves, each with
    the ``p`` columns of ``Z`` as right-hand sides, where solving per draw
    would need thousands.

    Returns
    -------
    ndarray of shape (D, len(rows))
    """
    import warnings

    from .samplers._utils._sparsax_utils import CachedSparseSolver

    Z = np.asarray(Z, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64).ravel()
    rows = np.asarray(rows, dtype=np.int64).ravel()
    solver = CachedSparseSolver([sp.csr_matrix(W)], W.shape[0])

    def at(t):
        return solver.solve([-float(t)], Z)[rows]  # (n_rows, p)

    uniq, inv = np.unique(theta, return_inverse=True)
    if uniq.size <= exact_below:
        out = np.empty((theta.size, rows.size))
        for u, t in enumerate(uniq):
            sel = inv == u
            out[sel] = beta[sel] @ at(t).T
        return out

    mid, half = 0.5 * (uniq[0] + uniq[-1]), 0.5 * (uniq[-1] - uniq[0])

    def nodes(N):
        return mid + half * np.cos(np.pi * np.arange(N + 1) / N)

    N = 16
    x = nodes(N)
    V = np.stack([at(t) for t in x])  # (N+1, n_rows, p)
    while True:
        new = nodes(2 * N)[1::2]
        V_new = np.stack([at(t) for t in new])
        approx = np.einsum("jk,krp->jrp", _barycentric(x, new), V)
        err = np.abs(approx - V_new).max() / max(np.abs(V).max(), np.finfo(float).tiny)
        V2 = np.empty((2 * N + 1,) + V.shape[1:])
        V2[0::2], V2[1::2] = V, V_new
        x, V, N = nodes(2 * N), V2, 2 * N
        if err <= tol:
            break
        if N + 1 >= max_nodes:
            warnings.warn(
                f"The trend's interpolation in theta did not reach tol={tol:g} with "
                f"{N + 1} points (last check {err:.1e}); solving at every draw.",
                RuntimeWarning,
                stacklevel=2,
            )
            out = np.empty((theta.size, rows.size))
            for u, t in enumerate(uniq):
                sel = inv == u
                out[sel] = beta[sel] @ at(t).T
            return out

    L = _barycentric(x, theta)  # (D, N+1)
    out = np.zeros((theta.size, rows.size))
    for k in range(N + 1):
        out += L[:, k : k + 1] * (beta @ V[k].T)
    return out
