r"""Resolvent–Kronecker gradient of the unrestricted flow log-determinant.

For the unrestricted 3-parameter flow model the system matrix is

.. math::

    W_F = \rho_d\,(I_n \otimes W) + \rho_o\,(W \otimes I_n) + \rho_w\,(W \otimes W)

an :math:`N \times N` operator with :math:`N = n^2`.  Sampling the flow
:math:`\rho`'s with a gradient-based sampler (NUTS/MALA) needs

.. math::

    g_k \;=\; \frac{\partial}{\partial \rho_k}\,\log|I_N - W_F|
        \;=\; -\,\operatorname{tr}\!\big(W_k (I_N - W_F)^{-1}\big),
    \qquad W_k \in \{I\otimes W,\; W\otimes I,\; W\otimes W\}.

Unlike the log-determinant *value* — which the ``"traces"`` method estimates from
spectral moments and which is catastrophically noise-amplified at scale for large
directed ``W`` (the multinomial coefficients blow up Hutchinson error) — each
gradient component is a **single** resolvent trace.  Its Hutchinson relative error
scales like :math:`1/\sqrt{N P}` (``P`` probes), so it *improves* with the flow
sample size ``N``.  Nothing here needs an eigendecomposition, so ``W`` may be
directed: the Kronecker structure lets

.. math::

    W_F\,\operatorname{vec}(X)
      = \operatorname{vec}\!\big(\rho_d\,WX + \rho_o\,XW^\top + \rho_w\,WXW^\top\big)

be applied in :math:`O(n\cdot\mathrm{nnz})`, and one sparse LU of
:math:`(I_N - W_F)^\top` solves for every probe.

This is the scalable, eigenvalue-free path for the unrestricted flow logdet; see
``resolvent_paper`` and the plan notes for the validation (relative error falling
as ``N`` grows).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import scipy.sparse as sp

from neighbayes._jax_dispatch import ensure_x64
from neighbayes._sparse_lu import CachedSparseSolver, _Pencil

__all__ = [
    "FlowKron",
    "flow_logdet_grad",
    "flow_logdet_value",
    "flow_logdet_value_and_grad",
]


def _as_csr(W) -> sp.csr_matrix:
    if sp.issparse(W):
        return W.tocsr().astype(np.float64)
    return sp.csr_matrix(np.asarray(W, dtype=np.float64))


class FlowKron:
    """Kronecker matvecs for the flow system built from an ``n x n`` weights ``W``.

    Holds ``W`` (CSR) and ``Wᵀ`` (CSR) once and applies the flow operators to a
    length-``N=n²`` vector by reshaping to ``n x n`` and using sparse–dense
    products.  All operators are :math:`O(n\\cdot\\mathrm{nnz}(W))`.
    """

    def __init__(self, W):
        self.W = _as_csr(W)
        self.Wt = self.W.T.tocsr()
        self.n = int(self.W.shape[0])
        self.N = self.n * self.n

    # NumPy's ``reshape`` is row-major, for which ``(A ⊗ B) vec(X) = vec(A X Bᵀ)``.
    # Hence I⊗W ↦ X Wᵀ, W⊗I ↦ W X, W⊗W ↦ W X Wᵀ.

    # -- individual W_k (for the trace contractions) ----------------------
    def matvec_Wd(self, x):
        """``(I ⊗ W) x`` = vec(X Wᵀ)."""
        return (x.reshape(self.n, self.n) @ self.Wt).ravel()

    def matvec_Wo(self, x):
        """``(W ⊗ I) x`` = vec(W X)."""
        return (self.W @ x.reshape(self.n, self.n)).ravel()

    def matvec_Ww(self, x):
        """``(W ⊗ W) x`` = vec(W X Wᵀ)."""
        return (self.W @ (x.reshape(self.n, self.n) @ self.Wt)).ravel()

    # -- solves with (I_N − W_Fᵀ) ------------------------------------------
    @cached_property
    def _transposed_terms(self) -> list[sp.csc_matrix]:
        """``I⊗Wᵀ``, ``Wᵀ⊗I`` and ``Wᵀ⊗Wᵀ``, whose sum at −ρ is ``−W_Fᵀ``."""
        I_n = sp.identity(self.n)
        pairs = (I_n, self.Wt), (self.Wt, I_n), (self.Wt, self.Wt)
        return [sp.kron(A, B, format="csc") for A, B in pairs]

    @cached_property
    def _solver(self) -> CachedSparseSolver:
        return CachedSparseSolver(self._transposed_terms, self.N)

    def solve_T(self, rho_d, rho_o, rho_w, rhs):
        """``(I_N − W_Fᵀ)⁻¹ rhs`` for ``rhs`` of shape (N,) or (N, P)."""
        return self._solver.solve([-rho_d, -rho_o, -rho_w], rhs)

    def _resolvent_T_pattern(self):
        """``(I_N − W_Fᵀ)`` as ``(rows, cols, const, d, o, w)``, for the JAX solves.

        The entries at ``rows``, ``cols`` are ``const - ρ_d·d - ρ_o·o - ρ_w·w``.
        """
        return _Pencil(self._transposed_terms, self.N).coo()


def flow_logdet_grad(
    W,
    rho_d: float,
    rho_o: float,
    rho_w: float,
    *,
    n_probes: int = 32,
    rng=None,
    probes: np.ndarray | None = None,
    return_probes: bool = False,
):
    r"""Stochastic estimate of ``∇_ρ log|I_N − W_F|`` from resolvent solves.

    Returns ``g = (g_d, g_o, g_w)`` where
    ``g_k = −tr(W_k (I_N − W_F)^{-1})``.  For each Rademacher probe ``z`` it solves
    the single system ``x̃ = (I_N − W_Fᵀ)^{-1} z`` (by sparse LU) and
    accumulates ``x̃ᵀ (W_k z)`` for all three ``k`` — so one solve per probe yields
    the whole gradient.

    Parameters
    ----------
    W : array or sparse
        The ``n x n`` (row-standardized, possibly directed) weights matrix.
    rho_d, rho_o, rho_w : float
        Flow spatial parameters.
    n_probes : int
        Number of Hutchinson probes (ignored if ``probes`` is given).
    rng : numpy Generator, optional
        Randomness source for fresh probes.
    probes : ndarray (N, P), optional
        **Frozen** probe matrix reused across ρ (columns are ±1 vectors).  Giving
        the same ``probes`` at every call yields a smooth, consistent gradient
        field suitable for MALA / pseudo-marginal correction.
    return_probes : bool
        Also return the probe matrix used (handy for freezing on the first call).

    Returns
    -------
    grad : ndarray (3,)
        ``(g_d, g_o, g_w)``.
    probes : ndarray (N, P), optional
        Only if ``return_probes``.
    """
    kron = W if isinstance(W, FlowKron) else FlowKron(W)
    N = kron.N

    if probes is None:
        rng = np.random.default_rng() if rng is None else rng
        probes = rng.choice([-1.0, 1.0], size=(N, int(n_probes))).astype(np.float64)
    else:
        probes = np.asarray(probes, dtype=np.float64)
        if probes.ndim == 1:
            probes = probes[:, None]
        if probes.shape[0] != N:
            raise ValueError(f"probes must have {N} rows; got {probes.shape[0]}.")

    P = probes.shape[1]
    Xt = kron.solve_T(rho_d, rho_o, rho_w, probes)
    acc = np.array(
        [
            sum(Xt[:, p] @ matvec(probes[:, p]) for p in range(P))
            for matvec in (kron.matvec_Wd, kron.matvec_Wo, kron.matvec_Ww)
        ]
    )
    grad = -acc / P

    if return_probes:
        return grad, probes
    return grad


def flow_logdet_value(
    W,
    rho_d: float,
    rho_o: float,
    rho_w: float,
    *,
    n_probes: int = 32,
    n_quad: int = 8,
    rng=None,
    probes: np.ndarray | None = None,
):
    r"""Estimate ``log|I_N − W_F(ρ)|`` by integrating the gradient along ``0→ρ``.

    Since ``W_F(tρ) = t\,W_F(ρ)`` is linear in ``ρ``,

    .. math::

        \log|I_N - W_F(\rho)|
          = \int_0^1 \frac{d}{dt}\log|I_N - W_F(t\rho)|\,dt
          = \int_0^1 \sum_k \rho_k\,g_k(t\rho)\,dt ,

    a 1-D integral of the (scalable, resolvent-estimated) gradient.  With
    ``n_quad`` Gauss–Legendre nodes this is exact given exact gradients, and
    inherits the gradient's :math:`1/\sqrt{N P}` accuracy otherwise — so, unlike
    the moment-based ``"traces"`` value, it *improves* with the flow sample size.

    A single **frozen** probe matrix is shared across all quadrature nodes
    (generated once here if not supplied) so the value is a smooth, consistent
    function of ``ρ`` — suitable for a Metropolis correction.
    """
    kron = W if isinstance(W, FlowKron) else FlowKron(W)
    rho = np.array([rho_d, rho_o, rho_w], dtype=np.float64)

    if probes is None:
        rng = np.random.default_rng() if rng is None else rng
        probes = rng.choice([-1.0, 1.0], size=(kron.N, int(n_probes))).astype(
            np.float64
        )

    nodes, weights = np.polynomial.legendre.leggauss(int(n_quad))
    nodes = 0.5 * (nodes + 1.0)  # map [-1,1] -> [0,1]
    weights = 0.5 * weights

    val = 0.0
    for t, wq in zip(nodes, weights):
        g = flow_logdet_grad(kron, t * rho_d, t * rho_o, t * rho_w, probes=probes)
        val += wq * float(rho @ g)
    return val


def flow_logdet_value_and_grad(
    W,
    rho_d: float,
    rho_o: float,
    rho_w: float,
    *,
    n_probes: int = 32,
    n_quad: int = 8,
    rng=None,
    probes: np.ndarray | None = None,
):
    """Return ``(value, grad)`` = ``(log|I_N−W_F|, ∇_ρ log|I_N−W_F|)``.

    The gradient is evaluated at ``ρ`` (the ``t=1`` endpoint) and the value by
    ray integration; both share the same frozen probes for consistency.
    """
    kron = W if isinstance(W, FlowKron) else FlowKron(W)
    if probes is None:
        rng = np.random.default_rng() if rng is None else rng
        probes = rng.choice([-1.0, 1.0], size=(kron.N, int(n_probes))).astype(
            np.float64
        )
    grad = flow_logdet_grad(kron, rho_d, rho_o, rho_w, probes=probes)
    value = flow_logdet_value(kron, rho_d, rho_o, rho_w, n_quad=n_quad, probes=probes)
    return value, grad


# ---------------------------------------------------------------------------
# JAX-native resolvent gradient (sparsax + equinox, fully jittable)
# ---------------------------------------------------------------------------


def _make_flow_kron_jax(kron: FlowKron, probes: np.ndarray, n_quad: int = 8):
    r"""Build a JAX-native, JIT-compilable flow logdet value+grad closure.

    Precomputes the fixed sparsax symbolic analysis and frozen probes as JAX
    arrays, then returns an ``eqx.filter_jit``-decorated function

    ``fn(rho_d, rho_o, rho_w) -> (value, grad3)``

    where the value is computed by ray integration (Gauss-Legendre quadrature
    of the gradient along ``0 → ρ``) and the gradient is the Hutchinson
    resolvent trace — all in JAX, with sparsax for the batched sparse solve.

    The Kronecker matvecs (``W_k @ x``) use sparse ``BCOO`` copies of ``W`` and
    ``Wᵀ`` on the ``n × n`` reshape (``O(n·nnz)`` per matvec) — ``W`` is never
    densified — while remaining fully jittable and vmappable.

    Parameters
    ----------
    kron : FlowKron
        The numpy-side Kronecker operator (provides ``W``, ``Wt``, ``n``,
        ``N``, and the COO pattern decomposition).
    probes : ndarray (N, P)
        Frozen Rademacher probe matrix.
    n_quad : int
        Number of Gauss-Legendre quadrature nodes for the ray integration.

    Returns
    -------
    callable
        ``(rho_d, rho_o, rho_w) -> (value: float, grad: jnp.ndarray(3,))``
        — JIT-compiled via ``eqx.filter_jit``.
    """
    import jax
    import jax.numpy as jnp

    ensure_x64()

    from neighbayes._jax_dispatch import _sparsax_available

    if not _sparsax_available():
        raise ImportError(
            "sparsax is required for the JAX-native flow resolvent path. "
            "Install with: pip install sparsax"
        )

    from neighbayes.samplers._utils._sparsax_lu import sparsax_lu

    n = kron.n

    # --- Precompute static data as JAX arrays ---
    # Sparse W and Wt as BCOO for Kronecker matvecs in JAX (O(n·nnz) per matvec)
    from jax.experimental.sparse import BCOO

    W_coo = kron.W.tocoo()
    Wt_coo = kron.Wt.tocoo()
    W_bcoo = BCOO.from_scipy_sparse(W_coo)
    Wt_bcoo = BCOO.from_scipy_sparse(Wt_coo)

    # Fixed sparsity pattern for all ρ; sparsax caches the fill-reducing
    # analysis internally keyed on (Ai, Aj), reused across solves.
    rows, cols, const_vals, coef_d, coef_o, coef_w = kron._resolvent_T_pattern()
    Ai = jnp.asarray(np.asarray(rows, dtype=np.int32))
    Aj = jnp.asarray(np.asarray(cols, dtype=np.int32))
    _const_vals = jnp.asarray(const_vals, dtype=jnp.float64)
    _coef_d = jnp.asarray(coef_d, dtype=jnp.float64)
    _coef_o = jnp.asarray(coef_o, dtype=jnp.float64)
    _coef_w = jnp.asarray(coef_w, dtype=jnp.float64)
    # KLU or UMFPACK, routed by the pattern.
    lu_solve = sparsax_lu(Ai, Aj, kron.N).solve

    # Frozen probes as JAX array
    probes_jax = jnp.asarray(probes, dtype=jnp.float64)  # (N, P)

    # Gauss-Legendre quadrature nodes/weights on [0, 1]
    nodes_np, weights_np = np.polynomial.legendre.leggauss(n_quad)
    nodes_np = 0.5 * (nodes_np + 1.0)
    weights_np = 0.5 * weights_np
    quad_nodes = jnp.asarray(nodes_np, dtype=jnp.float64)
    quad_weights = jnp.asarray(weights_np, dtype=jnp.float64)

    # --- JAX sparse matvec helpers ---
    def _matvec_Wd(x):
        """(I⊗W) x = vec(X Wᵀ) where x = vec(X), X is (n, n) row-major."""
        X = x.reshape(n, n)
        return (X @ Wt_bcoo).ravel()

    def _matvec_Wo(x):
        """(W⊗I) x = vec(W X)."""
        X = x.reshape(n, n)
        return (W_bcoo @ X).ravel()

    def _matvec_Ww(x):
        """(W⊗W) x = vec(W X Wᵀ)."""
        X = x.reshape(n, n)
        return (W_bcoo @ (X @ Wt_bcoo)).ravel()

    # --- Core gradient at a single (rd, ro, rw) ---
    def _grad_at(rd, ro, rw):
        """Hutchinson resolvent gradient at (rd, ro, rw)."""
        Ax = _const_vals - rd * _coef_d - ro * _coef_o - rw * _coef_w
        # Batched solve: all P probes at once → (N, P)
        Xt = lu_solve(Ai, Aj, Ax, probes_jax)

        # Accumulate x̃ᵀ (W_k z) for each probe, each k
        # Using vmap over probes for the contractions
        def _single_probe_contrib(z, xt):
            return jnp.array(
                [
                    xt @ _matvec_Wd(z),
                    xt @ _matvec_Wo(z),
                    xt @ _matvec_Ww(z),
                ]
            )

        # (P, 3)
        contribs = jax.vmap(_single_probe_contrib)(probes_jax.T, Xt.T)
        grad = -jnp.mean(contribs, axis=0)
        return grad

    # --- Value via ray integration ---
    def _value_at(rd, ro, rw):
        """log|I - W_F(ρ)| via ray integration of the gradient."""
        rho = jnp.array([rd, ro, rw])

        def _integrand(t):
            g = _grad_at(t * rd, t * ro, t * rw)
            return jnp.dot(rho, g)

        # Gauss-Legendre quadrature
        vals = jax.vmap(_integrand)(quad_nodes)
        return jnp.dot(quad_weights, vals)

    # --- Combined value + grad ---
    def _value_and_grad(rd, ro, rw):
        grad = _grad_at(rd, ro, rw)
        value = _value_at(rd, ro, rw)
        return value, grad

    # JIT-compile with equinox (static data is filtered out)
    try:
        import equinox as eqx

        _value_and_grad_jitted = eqx.filter_jit(_value_and_grad)
    except ImportError:
        # Fallback: plain jax.jit (all static data is captured in closure)
        _value_and_grad_jitted = jax.jit(_value_and_grad)

    return _value_and_grad_jitted
