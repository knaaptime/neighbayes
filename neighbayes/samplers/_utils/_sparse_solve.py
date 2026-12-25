r"""Sparse solves of ``I - rho W`` for the NumPy samplers and the models.

Everything here runs on ``scikit-sparse`` and never imports JAX; the JAX samplers
have their own solves (:mod:`._sparsax_lu`).

* :func:`make_sar_solver` picks a factorization of :math:`I - \rho W` from the
  weights: Cholesky (:class:`_DSymCholSolver`) when they are symmetrizable, LU
  (:class:`KluSarSolver`) when they are not.
* :class:`ResolventInterpolant` carries functions of :math:`(I - \rho W)^{-1}`
  across posterior draws from a few factorizations.
* :func:`profile_loglik_rho_grid` gives the reduced-form samplers their starting
  :math:`(\rho, \beta)`.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import njit

from ..._sparse_lu import CachedSparseSolver, _Pencil
from ._spatial_normal import CholmodFactor


@njit(cache=True, nogil=True)
def _inverse_diagonal(Lp, Li, Lx):
    r"""``diag((L L^T)^{-1})`` by Takahashi's recursion.

    The inverse's entries on the pattern of ``L`` determine one another from the
    last column back, so no other entry is computed.
    """
    n = Lp.size - 1
    Z = np.zeros(Lx.size)
    slot = np.full(n, -1, np.int64)  # where row i sits in the current column
    v = np.zeros(n)
    out = np.empty(n)
    for j in range(n - 1, -1, -1):
        a, b = Lp[j], Lp[j + 1]
        for p in range(a + 1, b):
            slot[Li[p]] = p
            v[p - a] = 0.0
        for p in range(a + 1, b):
            k = Li[p]
            v[p - a] += Lx[p] * Z[Lp[k]]
            for q in range(Lp[k] + 1, Lp[k + 1]):
                s = slot[Li[q]]
                if s >= 0:
                    v[s - a] += Lx[p] * Z[q]
                    v[p - a] += Lx[s] * Z[q]
        t = 0.0
        for p in range(a + 1, b):
            Z[p] = -v[p - a] / Lx[a]
            t += Lx[p] * Z[p]
            slot[Li[p]] = -1
        Z[a] = (1.0 / Lx[a] - t) / Lx[a]
        out[j] = Z[a]
    return out


class _DSymCholSolver:
    r"""Solve :math:`(I-\rho W)x = b` by Cholesky on the D-symmetrized twin.

    A row-standardized ``W = D^{-1}A`` with symmetric adjacency ``A`` is not
    itself symmetric, but it is similar to a symmetric matrix:

    .. math::

        S = D^{1/2} W D^{-1/2} = D^{-1/2} A D^{-1/2}.

    So :math:`M(\rho) = D^{1/2}(I-\rho W)D^{-1/2} = I - \rho S` is symmetric, and
    positive definite wherever ``ρ`` is inside the stability range.  ``M`` has
    ``W``'s own sparsity and :math:`\log\det(I - \rho W) = \log\det M`; solves map
    back as :math:`x = D^{-1/2} M^{-1} D^{1/2} b`.

    Parameters
    ----------
    W : scipy.sparse matrix, shape (n, n)
    d : ndarray, shape (n,)
        Symmetrizing diagonal, from :func:`_symmetrizing_diagonal`.
    """

    def __init__(self, W, d: np.ndarray) -> None:
        self._sq = np.sqrt(np.asarray(d, dtype=np.float64))
        S = sp.diags(self._sq) @ sp.csc_matrix(W) @ sp.diags(1.0 / self._sq)
        # CHOLMOD reads one triangle, so round-off asymmetry would change the
        # matrix being factored.
        self._M = _Pencil([0.5 * (S + S.T)], self._sq.size)
        self._chol = CholmodFactor(self._M.at([0.5]))
        self._rho = None  # the ρ of the held factor

    def factorize(self, rho: float) -> _DSymCholSolver:
        """Factor ``M = I − ρS``, unless ``rho`` is the last one factored."""
        rho = float(rho)
        if rho != self._rho:
            self._rho = None
            self._chol.factorize(self._M.at([-rho]))
            self._rho = rho
        return self

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``(I − ρW) x = rhs`` (vector or matrix RHS)."""
        rhs = np.asarray(rhs, dtype=np.float64)
        sq = self._sq[:, None] if rhs.ndim > 1 else self._sq
        return self._chol.solve(rhs * sq) / sq

    def logdet(self) -> float:
        """``log det(I − ρW)``, equal to ``log det M`` by similarity."""
        return self._chol.logdet()

    def inverse_diagonals(self, rho: np.ndarray) -> np.ndarray:
        r"""``(len(rho), n)``: ``diag((I − ρW)⁻¹)``, which the similarity keeps."""

        def lower(r):
            self.factorize(r)
            return self._chol.lower()

        with ThreadPoolExecutor() as pool:
            parts = pool.map(
                lambda L: _inverse_diagonal(L.indptr, L.indices, L.data),
                [lower(r) for r in rho],
            )
            out = np.empty((rho.size, self._sq.size))
            out[:, self._chol.perm] = list(parts)
        return out


class KluSarSolver:
    r"""Solve :math:`(I-\rho W)x = b` by LU, for a ``W`` with no symmetric twin.

    :class:`CachedSparseSolver` for one ``W``, with :class:`_DSymCholSolver`'s
    interface.
    """

    def __init__(self, W):
        self._lu = CachedSparseSolver([W], W.shape[0])

    def factorize(self, rho: float) -> KluSarSolver:
        """Factor ``A = I − ρW``, unless ``rho`` is the last one factored."""
        self._lu.factorize([-float(rho)])
        return self

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``(I − ρW) x = rhs`` (vector or matrix RHS)."""
        return self._lu.solve_factored(rhs)

    def logdet(self) -> float:
        """``log|det(I − ρW)|`` from the held LU factor."""
        return self._lu.logdet()


SarSolver = _DSymCholSolver | KluSarSolver


def make_sar_solver(W) -> SarSolver:
    r"""The :math:`(I-\rho W)` solver for this ``W``: ``factorize``, ``solve``, ``logdet``.

    Cholesky whenever ``W`` is D-symmetrizable, i.e. ``W = D^{-1}A`` for a
    symmetric adjacency ``A``, which covers every row-standardized undirected
    graph; LU for directed ``W`` (asymmetric k-nearest neighbors, flows).  Raw
    symmetry is not the test: row-standardizing divides each row by its own
    degree, so a symmetric adjacency generally yields an asymmetric ``W``.
    """
    W = sp.csc_matrix(W, dtype=np.float64)
    d = _symmetrizing_diagonal(W)
    return KluSarSolver(W) if d is None else _DSymCholSolver(W, d)


def _symmetrizing_diagonal(W_csc: sp.csc_matrix) -> np.ndarray | None:
    """Return a positive ``D`` with ``D^{1/2}WD^{-1/2}`` symmetric, else ``None``.

    :func:`neighbayes._logdet._symmetrize._recover_symmetrizing_diagonal` returns
    ``None`` for directed graphs but can return a sign-inconsistent ``D`` for
    weights that are not of the form ``D⁻¹A``, so ``D > 0`` and the symmetry of
    the result are checked too.
    """
    from ..._logdet._symmetrize import _recover_symmetrizing_diagonal

    d = _recover_symmetrizing_diagonal(sp.csr_matrix(W_csc))
    if d is None or not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        return None
    sq = np.sqrt(d)
    S = (sp.diags(sq) @ sp.csc_matrix(W_csc) @ sp.diags(1.0 / sq)).tocsr()
    diff = (S - S.T).tocoo()
    scale = max(np.abs(S.data).max(), 1.0) if S.nnz else 1.0
    if diff.nnz and np.max(np.abs(diff.data)) > 1e-9 * scale:
        return None
    return d


#: Bytes allowed for one batch of the inverse's columns.
_BATCH_BYTES = 256 * 1024 * 1024
#: Nodes factored together.
_NODE_BATCH = 8
#: Columns of the inverse solved together on one thread.
_THREAD_COLUMNS = 32
#: Node counts double from this one until the interpolant converges, up to the cap.
_START_NODES = 5
_MAX_NODES = 513


def _column_blocks(solver: CachedSparseSolver, rho: np.ndarray):
    """Yield ``(a, b, x)``, columns ``a:b`` of ``(I − ρW)⁻¹``, ``x`` ``(rho.size, n, b − a)``."""
    n = solver.n
    block = int(np.clip(_BATCH_BYTES // (8 * n * _NODE_BATCH), 1, n))
    factors = [solver.triangles([-r]) for r in rho]
    with ThreadPoolExecutor() as pool:
        for a in range(0, n, block):
            b = min(n, a + block)
            x = np.empty((rho.size, n, b - a))

            def fill(job):
                i, c = job
                d = min(b, c + _THREAD_COLUMNS)
                x[i, :, c - a : d - a] = factors[i].inverse_columns(c, d)

            starts = range(a, b, _THREAD_COLUMNS)
            list(pool.map(fill, [(i, c) for i in range(rho.size) for c in starts]))
            yield a, b, x


def fold_resolvent_columns(solver: CachedSparseSolver, rho, fold) -> np.ndarray:
    r"""``Σ_j fold(S(ρ) e_j)`` at each ``rho``: entrywise functions of the whole inverse.

    ``fold(C, i)`` takes a block of columns of :math:`S(\rho) = (I - \rho W)^{-1}`,
    ``(n, m)``, at ``rho[i]``, and returns its contribution; the blocks are
    summed, so the inverse is never held whole.  The nodes run on threads.
    """
    rho = np.atleast_1d(np.asarray(rho, dtype=np.float64))
    total = None
    with ThreadPoolExecutor() as pool:
        for _, _, x in _column_blocks(solver, rho):
            part = np.stack(list(pool.map(fold, x, range(rho.size))))
            total = part if total is None else total + part
    return total


def _multiplier_diagonal(W_csc: sp.csc_matrix, solver: CachedSparseSolver):
    r"""``rho -> (len(rho), n)``, the diagonal of :math:`(I - \rho W)^{-1}`.

    Selected inversion reads it off one Cholesky factor when ``W`` has a symmetric
    twin; a directed ``W`` needs all ``n`` columns of the inverse.
    """
    d = _symmetrizing_diagonal(W_csc)
    if d is not None:
        return _DSymCholSolver(W_csc, d).inverse_diagonals

    def by_columns(rho):
        out = np.empty((rho.size, solver.n))
        for a, b, x in _column_blocks(solver, rho):
            out[:, a:b] = x[:, np.arange(a, b), np.arange(b - a)]
        return out

    return by_columns


def _lobatto(K: int) -> np.ndarray:
    return np.cos(np.pi * np.arange(K) / (K - 1))


def _lagrange_weights(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``(x.size, K)``: each Chebyshev–Lobatto Lagrange polynomial at ``x``, barycentric."""
    w = (-1.0) ** np.arange(nodes.size)
    w[[0, -1]] *= 0.5
    diff = x[:, None] - nodes
    hit = diff == 0.0
    diff[hit] = 1.0
    t = w / diff
    L = t / t.sum(axis=1, keepdims=True)
    on_node = hit.any(axis=1)
    L[on_node] = hit[on_node]
    return L


class ResolventInterpolant:
    r"""Functions of :math:`S(\rho) = (I - \rho W)^{-1}` at many draws, from a few factors.

    Effects need some of :math:`S(\rho)B` (``rhs``), the row sums
    :math:`S(\rho)\mathbf 1`, the column sums :math:`S(\rho)^\top \mathbf 1` and
    :math:`\operatorname{diag} S(\rho)` at every posterior draw of the scalar
    :math:`\rho`.  Each is analytic in :math:`\rho`, so they are computed exactly
    at Chebyshev–Lobatto nodes over the draws' range and interpolated: node
    counts double, with no node recomputed, until the new nodes agree with the
    last interpolant to ``tol``.

    The nodes are in :math:`u = \operatorname{atanh}\rho`.  That sends the poles
    at :math:`\rho = \pm 1` to infinity, leaving :math:`1/(1 \mp \rho)` entire in
    :math:`u`, and every other pole :math:`1/\lambda` of a row-standardized
    :math:`W` at least :math:`\pi/4` off the real axis.  So the node count stays
    in the tens however near a draw comes to a bound, where a power series
    needs about :math:`30/(1 - |\rho|)` terms.

    Parameters
    ----------
    W : scipy.sparse matrix, shape (n, n)
    rho : ndarray, shape (G,)
        The draws to cover.
    rhs : ndarray, shape (n, k), optional
    row_sums, col_sums, diag : bool
        Which functions to carry.
    column_fold : callable, optional
        A function of every entry of :math:`S(\\rho)`, summed over its columns
        (:func:`fold_resolvent_columns`), carried as ``"fold"``.
    tol : float
        Relative agreement, per function, that stops the doubling.

    Attributes
    ----------
    values : dict
        ``"rhs"`` ``(K, n, k)``, ``"row_sums"``, ``"col_sums"`` and ``"diag"``
        ``(K, n)``, and ``"fold"`` ``(K, ...)``, at the ``K`` nodes; :meth:`weights`
        combines them at a draw.
    """

    def __init__(
        self,
        W,
        rho,
        *,
        rhs=None,
        row_sums: bool = False,
        col_sums: bool = False,
        diag: bool = False,
        column_fold=None,
        tol: float = 1e-10,
    ):
        W_csc = sp.csc_matrix(W, dtype=np.float64)
        n = W_csc.shape[0]
        rho = np.atleast_1d(np.asarray(rho, dtype=np.float64))
        self._scale = max(1.0, 1.001 * float(np.abs(rho).max()))
        u = np.arctanh(rho / self._scale)
        lo, hi = float(u.min()), float(u.max())
        if hi - lo < 1e-6:  # one value of rho: any small interval around it will do
            lo, hi = lo - 1e-3, hi + 1e-3
        self._mid, self._half = 0.5 * (lo + hi), 0.5 * (hi - lo)

        solver = CachedSparseSolver([W_csc], n)
        transposed = CachedSparseSolver([W_csc.T], n) if col_sums else None
        diagonal = _multiplier_diagonal(W_csc, solver) if diag else None
        columns = (
            [] if rhs is None else [np.asarray(rhs, dtype=np.float64).reshape(n, -1)]
        )
        k = columns[0].shape[1] if columns else 0
        if row_sums:
            columns.append(np.ones((n, 1)))
        B = np.hstack(columns) if columns else None

        def at_nodes(x):
            r = np.tanh(self._mid + self._half * x) * self._scale
            out: dict[str, list] = {}
            for a in range(0, r.size, _NODE_BATCH):
                part = r[a : a + _NODE_BATCH]
                if B is not None:
                    sol = solver.solve_batch(
                        -part[:, None],
                        np.broadcast_to(B, (part.size,) + B.shape),
                    )
                    if k:
                        out.setdefault("rhs", []).append(sol[..., :k])
                    if row_sums:
                        out.setdefault("row_sums", []).append(sol[..., -1])
                if col_sums:
                    sol = transposed.solve_batch(
                        -part[:, None],
                        np.ones((part.size, n, 1)),
                    )
                    out.setdefault("col_sums", []).append(sol[..., 0])
                if diag:
                    out.setdefault("diag", []).append(diagonal(part))
                if column_fold is not None:
                    out.setdefault("fold", []).append(
                        fold_resolvent_columns(solver, part, column_fold)
                    )
            return {name: np.concatenate(v) for name, v in out.items()}

        K = _START_NODES
        values = at_nodes(_lobatto(K))
        while True:
            K_next = 2 * K - 1
            fresh = _lobatto(K_next)[1::2]
            new = at_nodes(fresh)
            L = _lagrange_weights(_lobatto(K), fresh)
            error = 0.0
            for name, v in values.items():
                gap = np.abs(np.tensordot(L, v, axes=1) - new[name]).max()
                error = max(error, gap / max(np.abs(v).max(), 1e-300))
            merged = {}
            for name, v in values.items():
                m = np.empty((K_next,) + v.shape[1:])
                m[::2], m[1::2] = v, new[name]
                merged[name] = m
            values, K = merged, K_next
            if error < tol:
                break
            if K >= _MAX_NODES:
                warnings.warn(
                    f"The resolvent of W did not interpolate to {tol:.0e} in {K} "
                    f"nodes (last relative change {error:.1e}): rho {rho.min():.6f} "
                    f"to {rho.max():.6f} nearly reaches a pole of it.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
        self.values = values
        self._nodes = _lobatto(K)

    def weights(self, rho) -> np.ndarray:
        """``(len(rho), K)``: the weights that combine the node values at each ``rho``."""
        rho = np.atleast_1d(np.asarray(rho, dtype=np.float64))
        x = (np.arctanh(rho / self._scale) - self._mid) / self._half
        return _lagrange_weights(self._nodes, x)


def profile_loglik_rho_grid(
    y,
    X,
    W_sparse,
    *,
    rho_min: float = 0.05,
    rho_max: float = 0.95,
    rho_step: float = 0.05,
    rows=None,
):
    r"""Profile-log-likelihood ρ-grid search with cached sparse solves.

    For each candidate ρ on ``[rho_min, rho_max]`` step ``rho_step``, solves
    :math:`\tilde X = (I - \rho W)^{-1} X` and computes the Gaussian
    profile log-likelihood

    .. math::

        \ell_p(\rho) = -\tfrac{n}{2}\log\hat\sigma^2(\rho) - \tfrac{n}{2},
        \quad \hat\beta(\rho) = (\tilde X^\top \tilde X)^{-1} \tilde X^\top y,
        \quad \hat\sigma^2(\rho) = \tfrac{1}{n}\|y - \tilde X \hat\beta\|^2.

    The sparsity pattern of :math:`I - \rho W` is independent of ρ, so a
    single :class:`CachedSparseSolver` is built once and reused across the
    whole grid.

    Parameters
    ----------
    y, X : ndarray, shapes (m,) and (n, k)
        Response and design matrix; ``m = n`` unless ``rows`` is given.
    W_sparse : scipy.sparse matrix, shape (n, n)
        Row-standardized spatial weights.
    rho_min, rho_max, rho_step : float
        Grid definition.
    rows : boolean ndarray of shape (n,), optional
        Fit only these rows of :math:`\tilde X`, as when ``y`` is observed on a
        subset.  The filter is applied to all of ``X`` first, since it mixes
        every row.

    Returns
    -------
    best_rho : float
        Grid argmax of the profile log-likelihood.
    best_beta : ndarray, shape (k,)
        Least-squares β at ``best_rho``.
    best_ll : float
        Profile log-likelihood at ``best_rho``.  ``-np.inf`` when every solve
        failed (e.g. ρ outside the valid range for ``W``).
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    m = len(y)
    solver = CachedSparseSolver([W_sparse], n)
    # Inclusive of rho_max (up to floating-point slack): np.arange would drop
    # the endpoint, silently truncating the default grid at 0.90.
    n_steps = int(np.floor((rho_max - rho_min) / rho_step + 1e-9)) + 1
    grid = rho_min + rho_step * np.arange(max(n_steps, 1))
    best_rho, best_beta, best_ll = 0.0, np.zeros(k), -np.inf
    failures: list[tuple[float, str]] = []
    for rho_g in grid:
        try:
            Xtilde = solver.solve([-float(rho_g)], X)
            if rows is not None:
                Xtilde = Xtilde[rows]
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            # A singular / indefinite A_ρ means this ρ is outside the valid
            # range for W; skip it but keep a record so an all-failed grid
            # can say why rather than returning a bare -inf.
            failures.append((float(rho_g), str(exc)))
            continue
        beta_g = np.linalg.lstsq(Xtilde, y, rcond=None)[0]
        eta_g = Xtilde @ beta_g
        sig2_g = float(np.mean((y - eta_g) ** 2))
        if sig2_g > 1e-10:
            ll_g = -0.5 * m * np.log(sig2_g) - 0.5 * m
            if ll_g > best_ll:
                best_ll, best_rho, best_beta = ll_g, float(rho_g), beta_g.copy()
    if not np.isfinite(best_ll) and failures:
        warnings.warn(
            f"profile_loglik_rho_grid: every ρ in [{rho_min}, {rho_max}] failed to "
            f"solve ({len(failures)} candidates); first error at ρ={failures[0][0]}: "
            f"{failures[0][1]}",
            RuntimeWarning,
            stacklevel=2,
        )
    return best_rho, best_beta, best_ll
