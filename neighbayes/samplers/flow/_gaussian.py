r"""Resolvent-gradient sampler for the unrestricted Gaussian flow model.

Model: :math:`A(\rho)\,y = X\beta + \varepsilon`, ``A = I_N - W_F``,
:math:`W_F = \rho_d(I\otimes W) + \rho_o(W\otimes I) + \rho_w(W\otimes W)`,
:math:`\varepsilon \sim N(0, \sigma^2 I_N)`, ``N = n²``.

The conditional log-posterior for the flow parameters ``ρ`` is

.. math::

    \log p(\rho \mid \beta, \sigma^2)
      = \log|A(\rho)| - \frac{1}{2\sigma^2}\lVert A(\rho)y - X\beta\rVert^2
        + \log\pi(\rho),

where — crucially — ``A(ρ)y = y - ρ_d\,W_d y - ρ_o\,W_o y - ρ_w\,W_w y`` is *linear*
in ``ρ`` using the precomputed spatial lags ``W_k y``, so the data term and its
gradient are **exact and O(N)**.  Only the ``log|A|`` Jacobian and its gradient are
non-trivial; these come from the scalable resolvent-Kronecker estimator
(:mod:`neighbayes._logdet._flow_resolvent`), whose relative error *improves* with
``N`` — replacing the noise-amplified ``"traces"`` value method.

The sampler draws ``ρ`` given ``σ²`` with ``β`` integrated out under its Normal
prior (:class:`_Collapsed`), by MALA with a Laplace metric, then ``β`` and ``σ²``
from their conjugate conditionals: a blocked draw of ``(ρ, β)`` given ``σ²``.
Integrating ``β`` out removes the ``ρ``–``β`` coupling that made the conditional
step crawl (effective draws 2% of draws with ``β`` held, about half with it
integrated, at the same cost per iteration).

.. note::
   Per-step this needs a handful of Kronecker GMRES solves; it is intended for the
   GPU path (batched ``n x n`` matmuls) where it becomes competitive.  The exactness
   of the ``ρ`` gradient/target coupling is unit-tested against finite differences of
   the exact log-determinant; end-to-end ρ-ESS/sec is a GPU benchmark (see the plan).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.special import log_ndtr, ndtri_exp

from ..._logdet._flow_resolvent import (
    FlowKron,
    flow_logdet_value,
    flow_logdet_value_and_grad,
)
from .._utils._beta_prior import beta_prior_moments, beta_prior_precision
from ._filters import STABILITY_MARGIN, spectrum_corners, stable_start


def resolve_flow_logdet(W, method: str = "auto"):
    """Pick the unrestricted flow log-determinant backend.

    ``"auto"`` and ``"kron_traces"`` use the exact trace-moment method
    (:class:`~neighbayes._logdet._flow_kron_traces.FlowKronTraceLogdet`).

    Returns ``(logdet_value_and_grad or None, resolved_method)``; ``None`` means
    each chain's target builds its own resolvent estimator.
    """
    if method == "auto":
        method = "kron_traces"
    if method == "kron_traces":
        from ..._logdet._flow_kron_traces import FlowKronTraceLogdet

        return FlowKronTraceLogdet(W), method
    if method not in ("jax", "numpy"):
        raise ValueError(
            f"logdet_method must be 'auto', 'kron_traces', 'jax' or 'numpy', got {method!r}"
        )
    return None, method


def _target_logdet(target):
    """A target's ``log|A|`` value and gradient: the given one, or its resolvent.

    The resolvent estimator runs on frozen probes from the target's ``seed``
    (JAX unless ``logdet_method="numpy"`` or JAX is missing).
    """
    from ..._backends.sampler_helpers import jax_available

    if target.logdet_value_and_grad is not None:
        return target.logdet_value_and_grad
    rng = np.random.default_rng(target.seed)
    probes = rng.choice([-1.0, 1.0], size=(target.Nf, target.n_probes)).astype(
        np.float64
    )
    if target.logdet_method != "numpy" and jax_available():
        return _jax_logdet_value_and_grad(target.kron, probes, n_quad=target.n_quad)
    return _default_logdet_value_and_grad(target.kron, probes)


def _default_logdet_value_and_grad(kron, probes):
    """Resolvent value+grad closure sharing frozen probes across a chain."""

    def _fn(rho_d, rho_o, rho_w):
        return flow_logdet_value_and_grad(kron, rho_d, rho_o, rho_w, probes=probes)

    return _fn


def _jax_logdet_value_and_grad(kron, probes, n_quad=8):
    """JAX-native value+grad closure — sparsax solves, JIT-compiled via equinox.

    All P probes are solved in a single batched sparsax call, and the Hutchinson
    accumulation + ray integration are done in JAX.  The entire function is
    JIT-compiled, eliminating Python overhead per MALA step.
    """
    from ..._logdet._flow_resolvent import _make_flow_kron_jax

    fn = _make_flow_kron_jax(kron, probes, n_quad=n_quad)

    def _fn(rho_d, rho_o, rho_w):
        import jax.numpy as jnp

        v, g = fn(jnp.float64(rho_d), jnp.float64(rho_o), jnp.float64(rho_w))
        return float(v), np.asarray(g)

    return _fn


def _fe_jacobian(target, ld_val, ld_grad, rho):
    """The likelihood's Jacobian ``(value, grad)`` from ``log|A|`` and its gradient.

    ``jacobian_T·log|A|``, less ``m·log(1 - Σρ)`` under time fixed effects,
    whose derivative is ``m / (1 - Σρ)`` in each of the three parameters.
    """
    val = target.jacobian_T * ld_val
    grad = target.jacobian_T * np.asarray(ld_grad, dtype=np.float64)
    m = target.jacobian_shift
    if m:
        one_minus = 1.0 - float(np.sum(rho))
        val = val - m * np.log(one_minus)
        grad = grad + m / one_minus
    return val, grad


def _resolve_priors(target) -> None:
    """Fill a flow target's prior fields with their data-scaled defaults
    (Gelman et al.'s full covariance unless ``beta_sigma`` or ``beta_cov`` is
    given) and set ``prior_prec``, the prior precision matrix of ``β``."""
    from ...models._base._shared import gelman_default_beta_cov

    k = target.X.shape[1]
    no_scale = target.beta_sigma is None and target.beta_cov is None
    if target.beta_mu is None or no_scale:
        mu, cov = gelman_default_beta_cov(
            target.y, target.X, [f"x{j}" for j in range(k)]
        )
        target.beta_mu = mu if target.beta_mu is None else target.beta_mu
        if no_scale:
            target.beta_cov = cov
    target.beta_mu, cov = beta_prior_moments(
        target.beta_mu, target.beta_sigma, target.beta_cov, k
    )
    target.beta_sigma = np.sqrt(np.diag(cov))
    target.prior_prec = beta_prior_precision(
        target.beta_mu, target.beta_sigma, target.beta_cov, k
    )[1]
    target.sigma2_alpha = float(target.sigma2_alpha)
    if target.sigma2_beta is None:
        target.sigma2_beta = float(np.var(target.y))
    target.sigma2_beta = float(target.sigma2_beta)


class _Collapsed:
    r"""``β`` integrated out of the flow parameters' conditional given ``σ²``.

    With ``r(ρ) = a - Σ_k ρ_k A_k`` the filtered response less ``Z b₀`` and
    ``Z(ρ)`` the (filtered, for the SEM) design, ``P = Z'Z + σ² B₀⁻¹`` and
    ``m = P⁻¹ Z'r``, the Normal prior integrates to

    .. math::
        \log p(\rho \mid \sigma^2) = J\log|A| - \frac{r'r - r'Zm}{2\sigma^2}
            - \tfrac12 \log|P| + \text{const},

    whose gradient, by the envelope theorem, is ``J ∂log|A|`` plus
    ``res'(A_k - W_k X m)/σ² + tr(P⁻¹ Z' W_k X)``, ``res = r - Zm`` (the
    ``W_k X`` terms are the SEM's).  Every vector is a combination of the
    columns of ``V = [a, A, X, W_d X, W_o X, W_w X]``, so one Gram matrix
    ``V'V`` makes each evaluation ``O(k³)``.
    """

    def __init__(self, a, A, X, WX, prior_prec):
        self.k = X.shape[1]
        self.sem = WX is not None
        V = np.hstack([a[:, None], A, X] + (list(WX) if self.sem else []))
        self.G = V.T @ V
        self.nv = V.shape[1]
        self.prior_prec = np.asarray(prior_prec, dtype=np.float64)

    def _blocks(self, j):
        """The columns of ``W_j X`` in ``V``."""
        start = 4 + self.k * (j + 1)
        return slice(start, start + self.k)

    def value_and_grad(self, rho, sigma2):
        k, G = self.k, self.G
        cr = np.zeros(self.nv)
        cr[0] = 1.0
        cr[1:4] = -rho
        CZ = np.zeros((self.nv, k))
        CZ[4 : 4 + k] = np.eye(k)
        if self.sem:
            for j in range(3):
                CZ[self._blocks(j)] = -rho[j] * np.eye(k)
        Gcr = G @ cr
        Ztr = CZ.T @ Gcr
        P = CZ.T @ G @ CZ + sigma2 * self.prior_prec
        L = np.linalg.cholesky(P)
        m = scipy.linalg.cho_solve((L, True), Ztr)
        value = -0.5 * (cr @ Gcr - Ztr @ m) / sigma2 - np.sum(np.log(np.diag(L)))
        Gres = G @ (cr - CZ @ m)
        grad = Gres[1:4] / sigma2
        if self.sem:
            for j in range(3):
                b = self._blocks(j)
                grad[j] -= Gres[b] @ m / sigma2
                grad[j] += np.trace(scipy.linalg.cho_solve((L, True), CZ.T @ G[:, b]))
        return value, grad


def _draw_beta_sigma2(target, X, XtX, e, sigma2, rng):
    """``β | σ²`` under the Normal prior, then ``σ² | β`` under the IG prior.

    ``e`` is the filtered response (``A y`` for SAR, ``A y`` with ``X = A X``
    for SEM).  The β prior is independent of σ², so the two are drawn from
    their full conditionals in turn.  σ² counts ``n_eff`` observations (Lee &
    Yu's fixed-effects dimension for panels).
    """
    P0 = target.prior_prec
    P = XtX / sigma2 + P0
    L = np.linalg.cholesky(P)
    m = scipy.linalg.cho_solve((L, True), X.T @ e / sigma2 + P0 @ target.beta_mu)
    z = rng.standard_normal(X.shape[1])
    beta = m + scipy.linalg.solve_triangular(L, z, lower=True, trans="T")
    r = e - X @ beta
    a_n = target.sigma2_alpha + 0.5 * target.n_eff
    b_n = target.sigma2_beta + 0.5 * float(r @ r)
    sigma2 = 1.0 / rng.gamma(a_n, 1.0 / b_n)
    return beta, sigma2


class _RhoTarget:
    """``ρ``'s collapsed log-posterior and gradient, with the ``log|A|`` cache.

    The host sets ``collapsed`` (:class:`_Collapsed`), ``logdet_value_and_grad``,
    ``bounds`` and ``corners``.
    """

    def in_bounds(self, rho) -> bool:
        """Whether the prior is positive at ``rho``: inside ``bounds``, and stable."""
        lower, upper = self.bounds
        rho = np.asarray(rho, dtype=np.float64)
        return bool(
            lower <= rho.min()
            and rho.max() <= upper
            and (self.corners @ rho).max() < 1.0 - STABILITY_MARGIN
        )

    def logpost_and_grad(self, rho, sigma2):
        """``(logp, grad3)`` of ``log p(ρ | σ²)``, ``-inf`` outside the prior's region."""
        if not self.in_bounds(rho):
            self._cached_rho = None
            return -np.inf, np.zeros(3)
        return self.unbounded_logpost_and_grad(rho, sigma2)

    def unbounded_logpost_and_grad(self, rho, sigma2):
        """``(logp, grad3)`` of ``log p(ρ | σ²)``, ``β`` integrated out, under a flat ρ prior.

        ``log|A_panel| = T·log|I_N − W_F|`` so the log-determinant value/gradient
        are scaled by ``jacobian_T`` (``T``, or ``T − 1`` under Lee & Yu's
        pair-effect correction; ``1`` for the cross-section), less any
        time-effect ``m·log(1 − Σρ)`` (see :func:`_fe_jacobian`).  The per-period
        ``log|A|`` is cached (``_last_ld_val`` for the sampler's Jacobian, and
        for :meth:`logpost_cached` once ``σ²`` has moved).
        """
        rho = np.asarray(rho, dtype=np.float64)
        ld_val, ld_grad = self.logdet_value_and_grad(rho[0], rho[1], rho[2])
        self._cached_rho = rho.copy()
        self._cached_ld_val = ld_val
        self._cached_ld_grad = np.asarray(ld_grad, dtype=np.float64)
        return self.logpost_cached(rho, sigma2)

    def logpost_cached(self, rho, sigma2):
        """:meth:`logpost_and_grad` from the cached ``log|A|`` (``ρ`` must be unchanged)."""
        rho = np.asarray(rho, dtype=np.float64)
        self._last_ld_val = float(self._cached_ld_val)
        jac, jac_grad = _fe_jacobian(
            self, self._cached_ld_val, self._cached_ld_grad, rho
        )
        value, grad = self.collapsed.value_and_grad(rho, sigma2)
        return jac + value, jac_grad + grad


@dataclass
class FlowResolventTarget(_RhoTarget):
    """ρ-conditional log-posterior and gradient for the unrestricted flow model.

    Parameters
    ----------
    W : array or sparse
        The ``n x n`` (directed, row-standardized) weights matrix.
    y : ndarray (N,)
        Flow observations (``N = n²``).
    X : ndarray (N, k)
        Design matrix.
    logdet_value_and_grad : callable, optional
        ``(rho_d, rho_o, rho_w) -> (value, grad3)`` for ``log|A|``.  Defaults to the
        resolvent estimator with a fixed frozen-probe set (deterministic field).
        Inject an exact implementation for testing.
    bounds : (float, float)
        The flat prior's interval for each of the three parameters, which holds
        them where the filter is stable besides.
    corners : ndarray (4, 3), optional
        :func:`~neighbayes.samplers.flow._filters.spectrum_corners` of ``W``,
        which say where that is.
    """

    W: object
    y: np.ndarray
    X: np.ndarray
    T: int = 1
    logdet_value_and_grad: object = None
    bounds: tuple[float, float] = (-1.0, 1.0)
    corners: np.ndarray | None = None
    n_probes: int = 48
    seed: int | np.random.SeedSequence = 0
    logdet_method: str = "jax"
    n_quad: int = 8
    # Fixed-effects panels (Lee & Yu 2010): the Jacobian multiplier (default
    # ``T``; ``T`` itself still indexes periods), the independent observations
    # σ² counts (default ``Nf·T``), and the coefficient m of the time-effects
    # term -m·log(1 - ρ_d - ρ_o - ρ_w).
    jacobian_T: int | None = None
    n_eff: int | None = None
    jacobian_shift: float = 0.0
    # Priors, identical to the NUTS build: β ~ N(beta_mu, beta_cov), or
    # N(beta_mu, diag(beta_sigma²)) when only beta_sigma is given (default
    # Gelman et al. 2008's full covariance, scaled to y and each column of X),
    # and σ² ~ IG(sigma2_alpha, sigma2_beta) (default IG(2, Var y)).
    beta_mu: np.ndarray | None = None
    beta_sigma: np.ndarray | None = None
    beta_cov: np.ndarray | None = None
    sigma2_alpha: float = 2.0
    sigma2_beta: float | None = None

    def __post_init__(self):
        self.kron = FlowKron(self.W)
        if self.corners is None:
            self.corners = spectrum_corners(self.W)
        self.n = self.kron.n
        self.Nf = self.kron.N  # per-period flow count = n²
        self.T = int(self.T)
        self.Ntot = self.Nf * self.T
        self.jacobian_T = self.T if self.jacobian_T is None else int(self.jacobian_T)
        self.n_eff = self.Ntot if self.n_eff is None else int(self.n_eff)
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        self.X = np.asarray(self.X, dtype=np.float64)
        if self.y.shape[0] != self.Ntot:
            raise ValueError(
                f"y has length {self.y.shape[0]}, expected Nf*T = {self.Ntot}."
            )
        _resolve_priors(self)
        # Per-period spatial lags W_k y (stacked over T); make the data term
        # linear in ρ.  The panel operator is block-diagonal I_T ⊗ (I_N − W_F),
        # so each period's block gets the cross-sectional W_k.
        self.L = np.column_stack(
            [
                self._period_lag(self.y, self.kron.matvec_Wd),
                self._period_lag(self.y, self.kron.matvec_Wo),
                self._period_lag(self.y, self.kron.matvec_Ww),
            ]
        )
        self.XtX = self.X.T @ self.X
        self.collapsed = _Collapsed(
            self.y - self.X @ self.beta_mu,
            self.L,
            self.X,
            None,
            self.prior_prec,
        )
        self._last_ld_val = 0.0  # cached per-period log|A| for the Jacobian
        self._cached_rho = None  # cache key for logdet reuse after Gibbs
        self._cached_ld_val = 0.0
        self._cached_ld_grad = np.zeros(3)
        self.logdet_value_and_grad = _target_logdet(self)

    def _period_lag(self, vec, fn):
        """Apply the per-period flow operator ``fn`` to each length-``Nf`` block."""
        if self.T == 1:
            return fn(vec)
        out = np.empty_like(vec)
        for t in range(self.T):
            s = slice(t * self.Nf, (t + 1) * self.Nf)
            out[s] = fn(vec[s])
        return out

    # -- data helpers ------------------------------------------------------
    def Ay(self, rho):
        """``A(ρ) y = y - L ρ`` (linear in ρ; per-period for panels)."""
        return self.y - self.L @ np.asarray(rho, dtype=np.float64)

    def residual(self, rho, beta):
        """Pointwise Gaussian residual ``r = A(ρ)y − Xβ`` (length ``Ntot``)."""
        return self.Ay(rho) - self.X @ np.asarray(beta, dtype=np.float64)

    # -- conjugate Gibbs updates for β, σ² given ρ ------------------------
    def draw_beta_sigma2(self, rho, rng, sigma2):
        """Draw ``β | σ², ρ`` then ``σ² | β, ρ`` from their full conditionals."""
        e = self.Ay(rho)
        return _draw_beta_sigma2(self, self.X, self.XtX, e, sigma2, rng)


def _lag_matrix(kron: FlowKron, M: np.ndarray, which: str, T: int = 1) -> np.ndarray:
    """Apply ``W_k`` to each column of ``M`` (shape ``(Nf*T, k)``), per period."""
    M = np.asarray(M, dtype=np.float64)
    fn = {"d": kron.matvec_Wd, "o": kron.matvec_Wo, "w": kron.matvec_Ww}[which]
    Nf = kron.N
    out = np.empty_like(M)
    for j in range(M.shape[1]):
        col = M[:, j]
        if T == 1:
            out[:, j] = fn(col)
        else:
            for t in range(T):
                s = slice(t * Nf, (t + 1) * Nf)
                out[s, j] = fn(col[s])
    return out


@dataclass
class SEMFlowResolventTarget(_RhoTarget):
    """λ-conditional log-posterior/gradient for the unrestricted SEM flow model.

    Model: ``y = Xβ + u``, ``A(λ) u = ε`` with ``A = I_N − W_F(λ)``,
    ``ε ~ N(0, σ² I_N)``.  The whitened residual is ``r = A(y − Xβ) = ỹ − X̃β`` with
    ``ỹ = Ay``, ``X̃ = AX`` — both cheap linear-in-λ transforms via the precomputed
    lags ``W_k y`` and ``W_k X``.  ``β`` is a GLS draw on ``(X̃, ỹ)``; the log-det
    ``log|A|`` and its gradient come from the resolvent estimator (same as the SAR
    flow).  Implements the ``logpost_and_grad`` / ``draw_beta_sigma2`` interface so it
    reuses :func:`run_flow_resolvent_gibbs`.
    """

    W: object
    y: np.ndarray
    X: np.ndarray
    T: int = 1
    logdet_value_and_grad: object = None
    bounds: tuple[float, float] = (-1.0, 1.0)
    corners: np.ndarray | None = None
    n_probes: int = 48
    seed: int | np.random.SeedSequence = 0
    logdet_method: str = "jax"
    n_quad: int = 8
    # Fixed-effects panels (Lee & Yu 2010): the Jacobian multiplier (default
    # ``T``; ``T`` itself still indexes periods), the independent observations
    # σ² counts (default ``Nf·T``), and the coefficient m of the time-effects
    # term -m·log(1 - ρ_d - ρ_o - ρ_w).
    jacobian_T: int | None = None
    n_eff: int | None = None
    jacobian_shift: float = 0.0
    # Priors, identical to the NUTS build: β ~ N(beta_mu, beta_cov), or
    # N(beta_mu, diag(beta_sigma²)) when only beta_sigma is given (default
    # Gelman et al. 2008's full covariance, scaled to y and each column of X),
    # and σ² ~ IG(sigma2_alpha, sigma2_beta) (default IG(2, Var y)).
    beta_mu: np.ndarray | None = None
    beta_sigma: np.ndarray | None = None
    beta_cov: np.ndarray | None = None
    sigma2_alpha: float = 2.0
    sigma2_beta: float | None = None

    def __post_init__(self):
        self.kron = FlowKron(self.W)
        if self.corners is None:
            self.corners = spectrum_corners(self.W)
        self.n = self.kron.n
        self.Nf = self.kron.N
        self.T = int(self.T)
        self.Ntot = self.Nf * self.T
        self.jacobian_T = self.T if self.jacobian_T is None else int(self.jacobian_T)
        self.n_eff = self.Ntot if self.n_eff is None else int(self.n_eff)
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        self.X = np.asarray(self.X, dtype=np.float64)
        if self.y.shape[0] != self.Ntot:
            raise ValueError(
                f"y has length {self.y.shape[0]}, expected Nf*T = {self.Ntot}."
            )
        _resolve_priors(self)
        # Per-period lags of y (Ntot,3) and of each design column (Ntot,k).
        y2 = self.y[:, None]
        self.L_y = np.column_stack(
            [
                _lag_matrix(self.kron, y2, "d", self.T).ravel(),
                _lag_matrix(self.kron, y2, "o", self.T).ravel(),
                _lag_matrix(self.kron, y2, "w", self.T).ravel(),
            ]
        )
        self.WdX = _lag_matrix(self.kron, self.X, "d", self.T)
        self.WoX = _lag_matrix(self.kron, self.X, "o", self.T)
        self.WwX = _lag_matrix(self.kron, self.X, "w", self.T)
        WX = (self.WdX, self.WoX, self.WwX)
        self.collapsed = _Collapsed(
            self.y - self.X @ self.beta_mu,
            self.L_y - np.column_stack([M @ self.beta_mu for M in WX]),
            self.X,
            WX,
            self.prior_prec,
        )
        self._last_ld_val = 0.0  # cached per-period log|A| for the Jacobian
        self._cached_rho = None  # cache key for logdet reuse after Gibbs
        self._cached_ld_val = 0.0
        self._cached_ld_grad = np.zeros(3)
        self.logdet_value_and_grad = _target_logdet(self)

    def _whiten(self, rho):
        """Return ``(ỹ, X̃) = (Ay, AX)`` at the given λ (linear in λ)."""
        rho = np.asarray(rho, dtype=np.float64)
        ytil = self.y - self.L_y @ rho
        Xtil = self.X - (rho[0] * self.WdX + rho[1] * self.WoX + rho[2] * self.WwX)
        return ytil, Xtil

    def residual(self, rho, beta):
        """Pointwise whitened residual ``r = A(λ)(y − Xβ)`` (length ``Ntot``)."""
        ytil, Xtil = self._whiten(rho)
        return ytil - Xtil @ np.asarray(beta, dtype=np.float64)

    def draw_beta_sigma2(self, rho, rng, sigma2):
        """Draw ``β | σ², λ`` (GLS) then ``σ² | β, λ`` from their full conditionals."""
        ytil, Xtil = self._whiten(rho)
        return _draw_beta_sigma2(self, Xtil, Xtil.T @ Xtil, ytil, sigma2, rng)


def _laplace_metric(target, rho, sigma2, h=1e-4):
    """The inverse of the collapsed target's negative Hessian at ``rho``, or ``None``.

    The Hessian is a central difference of the exact gradient (six
    log-determinant evaluations); ``None`` where it is not negative definite.
    The differences may step over a bound of the prior, which the density goes
    smoothly past.  The ``log|A|`` cache is restored to ``rho``.
    """
    saved = (target._cached_ld_val, target._cached_ld_grad, target._cached_rho)
    H = np.empty((3, 3))
    for j in range(3):
        step = np.zeros(3)
        step[j] = h
        _, gp = target.unbounded_logpost_and_grad(rho + step, sigma2)
        _, gm = target.unbounded_logpost_and_grad(rho - step, sigma2)
        H[:, j] = (gp - gm) / (2.0 * h)
    target._cached_ld_val, target._cached_ld_grad, target._cached_rho = saved
    H = -0.5 * (H + H.T)
    if not np.all(np.isfinite(H)) or np.any(np.linalg.eigvalsh(H) <= 0.0):
        return None
    return np.linalg.inv(H)


class _BoxNormal:
    """Normal steps for ρ, cut to the box of its prior's bounds.

    Each coordinate is drawn from its Normal given those before it, cut to the
    box, and a step's density is the product of the cut conditionals, so the
    acceptance ratio is exact.  Uncut, a step from beside a bound that binds
    lands outside it almost surely, and the chain stands still.  The coordinates
    go in order of how far ``mode``, the uncut target's, lies past their bounds:
    the one a bound holds is drawn first, and the others follow it.
    """

    def __init__(self, metric, bounds, mode):
        self.lower, self.upper = bounds
        past = np.maximum(self.lower - mode, mode - self.upper)
        self.order = np.argsort(-past / np.sqrt(np.diag(metric)), kind="stable")
        self.L = np.linalg.cholesky(metric[np.ix_(self.order, self.order)])

    def _through(self, mean, scale, draw):
        """The point ``draw(k, at, sd, ...)`` gives coordinate by coordinate, and its log density."""
        x, z, logq = np.empty(3), np.zeros(3), 0.0
        for i, k in enumerate(self.order):
            at, sd = mean[k] + scale * (self.L[i, :i] @ z[:i]), scale * self.L[i, i]
            a, b = (self.lower - at) / sd, (self.upper - at) / sd
            # The mass between them, from the tail that keeps its digits.
            sign = -1.0 if a + b > 0.0 else 1.0
            if sign < 0.0:
                a, b = -b, -a
            log_a, log_b = log_ndtr(a), log_ndtr(b)
            log_mass = log_b + np.log1p(-np.exp(log_a - log_b))
            x[k] = draw(k, at, sign * sd, log_a, log_mass)
            z[i] = (x[k] - at) / sd
            logq -= 0.5 * z[i] ** 2 + log_mass
        return x, logq

    def draw(self, mean, scale, rng):
        """A draw from ``N(mean, scale² metric)``, cut to the box, and its log density."""

        def cut_normal(k, at, sd, log_a, log_mass):
            log_u = np.log1p(-rng.random())
            step = sd * ndtri_exp(np.logaddexp(log_a, log_u + log_mass))
            return min(max(at + step, self.lower), self.upper)

        return self._through(mean, scale, cut_normal)

    def logq(self, x, mean, scale) -> float:
        return self._through(mean, scale, lambda k, *_: x[k])[1]


#: The independence proposal a chain may switch to at the half-tuning metric
#: refresh: a multivariate t with these degrees of freedom, on trial for
#: ``_LAPLACE_T_TRIAL`` iterations, kept when its acceptance there reaches
#: ``_LAPLACE_T_KEEP``.  On rook flows of 49 and 144 regions with no bound
#: binding (2026-12-25) it accepts 0.71–0.80 over most of the stable region, for
#: about 12% more effective draws per log-determinant call than MALA, and
#: 0.58–0.69 near its edges, for 0.35 to 1.3 times as many.  Within a few
#: thousandths of an edge it can stall, and the trial returns the chain to MALA.
_LAPLACE_T_DF = 7.0
_LAPLACE_T_TRIAL = 100
_LAPLACE_T_KEEP = 0.5


class _LaplaceT:
    """A multivariate t independence proposal for ρ: location ``m``, scale Cholesky ``L``."""

    def __init__(self, m, L):
        self.m, self.L = np.asarray(m, dtype=np.float64), L
        self.Linv = np.linalg.inv(L)

    def logq(self, rho) -> float:
        z = self.Linv @ (rho - self.m)
        return -0.5 * (_LAPLACE_T_DF + 3.0) * np.log1p(z @ z / _LAPLACE_T_DF)

    def draw(self, rng) -> np.ndarray:
        z = rng.standard_normal(3)
        return self.m + self.L @ (
            z / np.sqrt(rng.chisquare(_LAPLACE_T_DF) / _LAPLACE_T_DF)
        )


def run_flow_resolvent_gibbs(
    target: FlowResolventTarget,
    *,
    draws: int = 1000,
    tune: int = 500,
    step_size: float = 5e-4,
    target_accept: float = 0.57,
    rho_init=None,
    seed: int = 0,
    compute_log_likelihood: bool = True,
    progressbar: bool = True,
    chain_idx: int = 0,
    progress_manager=None,
):
    """MALA on ``ρ | σ²`` (``β`` integrated out), then ``β``, ``σ²``, for the unrestricted flows.

    Returns a dict of stacked posterior draws for ``rho_d, rho_o, rho_w, beta, sigma``,
    plus ``log_abs_det`` (per-draw ``log|A|``) and — when ``compute_log_likelihood`` —
    ``loglik`` (per-draw pointwise log-likelihood *including* the change-of-variables
    Jacobian, spread uniformly), so the caller can build a ``log_likelihood`` group
    for LOO/WAIC.  The MALA proposal is preconditioned by a Laplace metric, the
    inverse negative Hessian of the collapsed target, refreshed at a quarter and
    a half of tuning and frozen after; ``step_size`` is the isotropic step
    before the first refresh.  The step size is adapted during tuning toward
    ``target_accept`` (≈0.57 is optimal for MALA).  Proposals are cut to the
    prior's box (:class:`_BoxNormal`).  This is the reference driver; for large
    ``N`` run the GMRES solves on GPU.

    At the half-tuning refresh the chain tries an independence proposal, a t at
    the Laplace (one Newton step from the chain's ρ, the metric as scale), for
    ``_LAPLACE_T_TRIAL`` iterations, and keeps it for the rest of the run if
    its acceptance there reaches ``_LAPLACE_T_KEEP``; otherwise MALA resumes,
    still adapting.  Where the posterior is near-Gaussian the t mixes faster;
    near the stationarity wall it fails the trial.  ``rho_independence`` in the
    result says which the chain kept.  A Laplace centered outside the prior's
    region, or a warmup too short for the trial, keeps MALA.
    """
    rng = np.random.default_rng(seed)
    rho = (
        stable_start(*target.bounds, target.corners)
        if rho_init is None
        else np.asarray(rho_init, dtype=np.float64)
    )
    beta, sigma2 = target.draw_beta_sigma2(rho, rng, target.sigma2_beta)
    logp, grad = target.logpost_and_grad(rho, sigma2)

    out = {k: [] for k in ("rho_d", "rho_o", "rho_w", "beta", "sigma", "log_abs_det")}
    if compute_log_likelihood:
        out["loglik"] = []
    _half_log_2pi = 0.5 * np.log(2.0 * np.pi)
    log_eps = np.log(step_size)
    metric = np.eye(3)
    steps = _BoxNormal(metric, target.bounds, rho)
    refresh = {tune // 4, tune // 2} - {0}
    # The Laplace t's trial ends inside warmup, or there is none.
    trial_end = tune // 2 + _LAPLACE_T_TRIAL
    has_trial = tune // 2 > 0 and trial_end < tune
    laplace_t, trial_accept, kept_t = None, 0.0, False
    accepted_window = 0
    window = 0
    for it in range(tune + draws):
        # Save cached logdet so we can restore it if the proposal is rejected
        # (logpost_and_grad overwrites _cached_ld_val with the proposed ρ's
        # logdet).
        _saved_ld_val = target._cached_ld_val
        _saved_ld_grad = target._cached_ld_grad
        _saved_cached_rho = target._cached_rho
        accept = 0.0
        if laplace_t is None:
            # --- MALA proposal on ρ | σ², preconditioned by the metric ---
            eps = np.exp(log_eps)
            scale = np.sqrt(2 * eps)
            prop, q_fwd = steps.draw(rho + eps * metric @ grad, scale, rng)
            logp_p, grad_p = target.logpost_and_grad(prop, sigma2)
            if np.isfinite(logp_p):
                q_bwd = steps.logq(rho, prop + eps * metric @ grad_p, scale)
                log_alpha = (logp_p - logp) + (q_bwd - q_fwd)
                accept = min(1.0, np.exp(min(0.0, log_alpha)))
                if np.log(rng.uniform()) < log_alpha:
                    rho, logp, grad = prop, logp_p, grad_p
                else:
                    # Proposal rejected: restore the cache to the current ρ's logdet.
                    target._cached_ld_val = _saved_ld_val
                    target._cached_ld_grad = _saved_ld_grad
                    target._cached_rho = _saved_cached_rho
            else:
                target._cached_ld_val = _saved_ld_val
                target._cached_ld_grad = _saved_ld_grad
                target._cached_rho = _saved_cached_rho
        else:
            # --- independence proposal on ρ | σ², from the Laplace t ---
            prop = laplace_t.draw(rng)
            # Outside the prior's region the target is zero: rejected before
            # any log-determinant call.
            if target.in_bounds(prop):
                logp_p, grad_p = target.logpost_and_grad(prop, sigma2)
                log_alpha = (logp_p - laplace_t.logq(prop)) - (
                    logp - laplace_t.logq(rho)
                )
                accept = min(1.0, np.exp(min(0.0, log_alpha)))
                if np.log(rng.uniform()) < log_alpha:
                    rho, logp, grad = prop, logp_p, grad_p
                else:
                    target._cached_ld_val = _saved_ld_val
                    target._cached_ld_grad = _saved_ld_grad
                    target._cached_rho = _saved_cached_rho
            if it <= trial_end:
                trial_accept += accept
        # --- step-size and metric adaptation (during tuning, under MALA) ---
        if it < tune and laplace_t is None:
            accepted_window += accept
            window += 1
            if window == 50:
                rate = accepted_window / window
                log_eps += 0.5 * (rate - target_accept)  # nudge toward target
                accepted_window = 0
                window = 0
            if it in refresh:
                laplace = _laplace_metric(target, rho, sigma2)
                if laplace is not None:
                    metric = laplace
                    # The Laplace: one Newton step from ρ, the metric as scale.
                    mode = rho + metric @ grad
                    steps = _BoxNormal(metric, target.bounds, mode)
                    # The metric carries the scale: restart near MALA's optimum.
                    log_eps = np.log(0.5)
                    accepted_window = window = 0
                    if it == tune // 2 and has_trial and target.in_bounds(mode):
                        laplace_t = _LaplaceT(mode, np.linalg.cholesky(metric))
        elif laplace_t is not None and it == trial_end:
            kept_t = trial_accept / _LAPLACE_T_TRIAL >= _LAPLACE_T_KEEP
            if not kept_t:
                laplace_t = None  # MALA resumes, still adapting
        # --- β, σ² given ρ: β first, so (ρ, β) is a blocked draw given σ² ---
        beta, sigma2 = target.draw_beta_sigma2(rho, rng, sigma2)
        # ρ unchanged: σ² moved, so reuse the cached logdet.
        logp, grad = target.logpost_cached(rho, sigma2)
        if it >= tune:
            out["rho_d"].append(rho[0])
            out["rho_o"].append(rho[1])
            out["rho_w"].append(rho[2])
            out["beta"].append(beta.copy())
            out["sigma"].append(np.sqrt(sigma2))
            # log|A| for this draw (cached by the last logpost_and_grad call above).
            ld_val = target._last_ld_val
            jac, _ = _fe_jacobian(target, ld_val, np.zeros(3), rho)
            out["log_abs_det"].append(jac)
            if compute_log_likelihood:
                # Pointwise Gaussian log-density of the whitened/filtered residual,
                # plus the joint change-of-variables Jacobian T·log|A| spread evenly
                # across all Ntot observations (matches the PyMC-path convention).
                r = target.residual(rho, beta)
                ll = (
                    -_half_log_2pi
                    - 0.5 * np.log(sigma2)
                    - 0.5 * (r * r) / sigma2
                    + jac / target.Ntot
                )
                out["loglik"].append(ll)
        # --- progress bar ---
        if progress_manager is not None:
            progress_manager.update(chain_idx, it, tuning=it < tune)
    result = {k: np.asarray(v) for k, v in out.items()}
    result["rho_independence"] = kept_t
    return result


def _sample_flow_chains(
    target_cls,
    W,
    y,
    X,
    *,
    param_prefix: str,
    T: int,
    draws: int,
    tune: int,
    chains: int,
    step_size: float,
    n_probes: int,
    coord_names,
    logdet_value_and_grad,
    random_seed,
    compute_log_likelihood: bool = True,
    progressbar: bool = True,
    n_jobs: int = -1,
    logdet_method: str = "auto",
    n_quad: int = 8,
    bounds: tuple[float, float] = (-1.0, 1.0),
    fe_dims: dict | None = None,
    priors: dict | None = None,
):
    """Run ``chains`` MALA-within-Gibbs chains for a flow target → DataTree.

    ``fe_dims`` (``jacobian_T``, ``n_eff``, ``jacobian_shift``) carries a
    fixed-effects panel's likelihood dimensions to the target.

    ``bounds`` is the flat prior's interval for each spatial parameter, which is
    held besides to where the filter is stable, the count flows' region
    (:func:`~neighbayes.samplers.flow._filters.spectrum_corners`).

    ``param_prefix`` is ``"rho"`` (SAR flow) or ``"lam"`` (SEM flow); λ and ρ are
    otherwise interchangeable (same resolvent log-det, same sampler).  The returned
    ``DataTree`` carries the per-draw Jacobian ``log|A|`` in ``sample_stats`` and
    — when ``compute_log_likelihood`` — a pointwise ``log_likelihood`` group (Gaussian
    density + change-of-variables Jacobian) so ``az.loo`` work directly.

    Chains run in worker processes unless ``n_jobs=1``
    (:func:`~.._utils._chains.run_chains`).
    """
    import arviz as az

    k = np.asarray(X).shape[1]
    if coord_names is None:
        coord_names = [f"x{j}" for j in range(k)]

    from .._utils._chains import run_chains
    from .._utils._seeds import spawn_chain_seeds

    seeds = spawn_chain_seeds(random_seed, chains)

    if logdet_value_and_grad is None:
        # Built once and shared by every chain: the exact method's trace moments
        # are the one-time cost.
        logdet_value_and_grad, logdet_method = resolve_flow_logdet(W, logdet_method)
    corners = spectrum_corners(W)

    def _chain_fn(chain_id, seed, progress):
        target = target_cls(
            W,
            y,
            X,
            T=T,
            **(fe_dims or {}),
            **(priors or {}),
            logdet_value_and_grad=logdet_value_and_grad,
            bounds=bounds,
            corners=corners,
            n_probes=n_probes,
            seed=seed,
            logdet_method=logdet_method,
            n_quad=n_quad,
        )
        return run_flow_resolvent_gibbs(
            target,
            draws=draws,
            tune=tune,
            step_size=step_size,
            seed=seed,
            compute_log_likelihood=compute_log_likelihood,
            chain_idx=chain_id,
            progress_manager=progress,
        )

    posts = run_chains(
        _chain_fn,
        seeds,
        draws=draws,
        tune=tune,
        n_jobs=n_jobs,
        progressbar=progressbar,
        model_type="flow",
    )

    def _stack(key):
        return np.stack([p[key] for p in posts], axis=0)

    posterior = {
        f"{param_prefix}_d": _stack("rho_d"),
        f"{param_prefix}_o": _stack("rho_o"),
        f"{param_prefix}_w": _stack("rho_w"),
        "sigma": _stack("sigma"),
        "beta": _stack("beta"),
    }
    # Per-draw Jacobian log|A| (Lee & Yu-scaled for FE panels) is always attached so the
    # change-of-variables correction is available on the arviz object.
    sample_stats = {"log_abs_det": _stack("log_abs_det")}
    groups = {"posterior": posterior, "sample_stats": sample_stats}
    if compute_log_likelihood:
        groups["log_likelihood"] = {"obs": _stack("loglik")}
    idata = az.from_dict(
        groups,
        coords={"coefficient": list(coord_names)},
        dims={"beta": ["coefficient"]},
    )
    # Per chain, 1 where the ρ step kept the Laplace t after its warmup trial.
    idata.attrs["rho_independence"] = [int(p["rho_independence"]) for p in posts]
    return idata


def sample_flow_resolvent(
    W,
    y,
    X,
    *,
    T: int = 1,
    draws: int = 1000,
    tune: int = 500,
    chains: int = 2,
    step_size: float = 5e-4,
    n_probes: int = 48,
    n_quad: int = 8,
    coord_names=None,
    logdet_value_and_grad=None,
    random_seed=None,
    compute_log_likelihood: bool = True,
    progressbar: bool = True,
    n_jobs: int = -1,
    logdet_method: str = "auto",
    bounds: tuple[float, float] = (-1.0, 1.0),
    fe_dims: dict | None = None,
    priors: dict | None = None,
):
    """Sample the unrestricted **SAR** flow posterior → ``xarray.DataTree``.

    Builds a :class:`FlowResolventTarget` from ``(W, y, X)`` and runs ``chains``
    MALA-within-Gibbs chains, packaging ``rho_d, rho_o, rho_w, beta, sigma``.  ``T>1``
    handles the panel (stacked over ``T`` periods; log-det scaled by ``T``).
    ``logdet_method`` selects the log-det backend (see :func:`resolve_flow_logdet`;
    ``"auto"`` is exact for undirected ``W``); ``logdet_value_and_grad`` overrides it
    with any ``(ρ_d, ρ_o, ρ_w) -> (value, grad)`` callable.  The prior is flat over
    ``bounds``, one interval for all three parameters, where the filter is stable.
    The per-draw Jacobian ``log|A|`` is attached in ``sample_stats``; with
    ``compute_log_likelihood`` (default) a pointwise ``log_likelihood`` group
    (Gaussian density + Jacobian) is added for LOO/WAIC — set it ``False`` to skip
    the ``(chains, draws, N)`` allocation at very large ``N``.
    """
    return _sample_flow_chains(
        FlowResolventTarget,
        W,
        y,
        X,
        param_prefix="rho",
        T=T,
        draws=draws,
        tune=tune,
        chains=chains,
        step_size=step_size,
        n_probes=n_probes,
        coord_names=coord_names,
        logdet_value_and_grad=logdet_value_and_grad,
        random_seed=random_seed,
        compute_log_likelihood=compute_log_likelihood,
        progressbar=progressbar,
        n_jobs=n_jobs,
        logdet_method=logdet_method,
        n_quad=n_quad,
        bounds=bounds,
        fe_dims=fe_dims,
        priors=priors,
    )


def sample_sem_flow_resolvent(
    W,
    y,
    X,
    *,
    T: int = 1,
    draws: int = 1000,
    tune: int = 500,
    chains: int = 2,
    step_size: float = 5e-4,
    n_probes: int = 48,
    n_quad: int = 8,
    coord_names=None,
    logdet_value_and_grad=None,
    random_seed=None,
    compute_log_likelihood: bool = True,
    progressbar: bool = True,
    n_jobs: int = -1,
    logdet_method: str = "auto",
    bounds: tuple[float, float] = (-1.0, 1.0),
    fe_dims: dict | None = None,
    priors: dict | None = None,
):
    """Sample the unrestricted **SEM** flow posterior → ``xarray.DataTree``.

    Same resolvent log-det and sampler as the SAR flow; the data term uses the
    whitened residual ``A(y−Xβ)`` and a GLS ``β`` draw.  ``T>1`` handles the panel.
    The prior is flat over ``bounds`` where the filter is stable.
    Packages ``lam_d, lam_o, lam_w, beta, sigma`` with the per-draw Jacobian ``log|A|``
    in ``sample_stats`` and (default) a pointwise ``log_likelihood`` group for LOO/WAIC.
    """
    return _sample_flow_chains(
        SEMFlowResolventTarget,
        W,
        y,
        X,
        param_prefix="lam",
        T=T,
        draws=draws,
        tune=tune,
        chains=chains,
        step_size=step_size,
        n_probes=n_probes,
        coord_names=coord_names,
        logdet_value_and_grad=logdet_value_and_grad,
        random_seed=random_seed,
        compute_log_likelihood=compute_log_likelihood,
        progressbar=progressbar,
        n_jobs=n_jobs,
        logdet_method=logdet_method,
        n_quad=n_quad,
        bounds=bounds,
        fe_dims=fe_dims,
        priors=priors,
    )


def _poly_terms(degree: int):
    """Exponent tuples ``(a, b, c)`` for all 3-variable monomials up to ``degree``."""
    terms = [(0, 0, 0)]
    for total in range(1, int(degree) + 1):
        for a in range(total + 1):
            for b in range(total - a + 1):
                terms.append((a, b, total - a - b))
    return terms


def _poly_design(R, terms, mu, sd):
    """Centered/scaled monomial design matrix for points ``R`` (shape ``(M, 3)``)."""
    Z = (np.asarray(R, dtype=np.float64) - mu) / sd
    cols = [(Z[:, 0] ** a) * (Z[:, 1] ** b) * (Z[:, 2] ** c) for (a, b, c) in terms]
    return np.column_stack(cols)


def attach_flow_log_abs_det(
    idata,
    W,
    *,
    T: int = 1,
    param_names=("rho_d", "rho_o", "rho_w"),
    n_probes: int = 16,
    n_quad: int = 6,
    seed: int = 0,
    n_surrogate: int = 64,
    surrogate_degree: int = 3,
    exact_max_n: int = 1200,
):
    """Attach the per-draw flow Jacobian ``T·log|A(ρ)|`` to ``idata.sample_stats``.

    A **diagnostic** for the count (Negative-Binomial) flow models, whose discrete
    sampling density carries no ``|A|`` change-of-variables term — so, unlike the
    Gaussian flow models, this value must *not* enter the pointwise
    ``log_likelihood`` (that would bias LOO/WAIC).  It is instead exposed under
    ``sample_stats["log_abs_det"]`` for inspection and reporting, matching the
    ``log_abs_det`` the Gaussian resolvent sampler already records.

    The per-node ``log|A(ρ)|`` uses the right tool for the scale: an **exact
    eigenvalue** double-sum when ``n ≤ exact_max_n`` (cheap and exact for small W —
    all the cross-sectional flows and every test), and the scalable **resolvent**
    value (frozen probes) only for the large directed W where eigendecomposition is
    infeasible.  Because ``log|A(ρ)|`` is *analytic* in the three flow parameters and
    the posterior ρ occupy a tiny compact region, when there are more draws than nodes
    the value is evaluated at ``n_surrogate`` representative ρ-nodes and a low-degree
    polynomial surrogate (``surrogate_degree``) is fit and predicted at every draw —
    collapsing thousands of per-draw evaluations to a few dozen, with surrogate error
    far below the value's own accuracy.  ``param_names`` selects the posterior flow
    parameters (``rho_*`` for SAR, ``lam_*`` for SEM).  Written in place; ``idata`` is
    returned.
    """
    import xarray as xr

    post = idata.posterior
    # Best-effort diagnostic: models without the three spatial-filter parameters
    # (e.g. the aspatial NegBinFlow, where A = I so log|A| = 0) have nothing to
    # report, so skip rather than raise.
    if not all(name in post.data_vars for name in param_names):
        return idata
    rd = np.asarray(post[param_names[0]].values)  # (chain, draw)
    ro = np.asarray(post[param_names[1]].values)
    rw = np.asarray(post[param_names[2]].values)
    shape = rd.shape[:2]
    R = np.column_stack([rd.ravel(), ro.ravel(), rw.ravel()])  # (M_all, 3)
    m_all = R.shape[0]

    kron = FlowKron(W)
    if kron.n <= int(exact_max_n):
        # Exact eigenvalue double-sum: log|A| = Σ_ij log|1 − (ρ_o λ_i + ρ_d λ_j
        # + ρ_w λ_i λ_j)|.  Directed W → complex spectrum; |·| is the modulus.
        Wd = W.toarray() if hasattr(W, "toarray") else np.asarray(W, dtype=np.float64)
        lam = np.linalg.eigvals(Wd)
        li, lj = lam[:, None], lam[None, :]
        lij = li * lj

        def _value_at(points):
            out = np.empty(len(points), dtype=np.float64)
            for i, (a, b, c) in enumerate(points):
                out[i] = float(
                    np.sum(np.log(np.abs(1.0 - (b * li + a * lj + c * lij))))
                )
            return out
    else:
        rng = np.random.default_rng(seed)
        probes = rng.choice([-1.0, 1.0], size=(kron.N, int(n_probes))).astype(
            np.float64
        )

        def _value_at(points):
            return np.array(
                [
                    flow_logdet_value(
                        kron, *map(float, p), probes=probes, n_quad=n_quad
                    )
                    for p in points
                ]
            )

    if m_all <= int(n_surrogate):
        # Few enough draws to evaluate directly.
        vals = _value_at(R)
    else:
        # Fit a smooth polynomial surrogate on a spread-out node subset, predict all.
        terms = _poly_terms(surrogate_degree)
        mu = R.mean(0)
        sd = R.std(0)
        sd[sd == 0.0] = 1.0
        node_idx = np.linspace(0, m_all - 1, int(n_surrogate)).astype(int)
        nodes = R[node_idx]
        node_vals = _value_at(nodes)
        coef, *_ = np.linalg.lstsq(
            _poly_design(nodes, terms, mu, sd), node_vals, rcond=None
        )
        vals = _poly_design(R, terms, mu, sd) @ coef

    lad = (T * vals).reshape(shape)
    da = xr.DataArray(lad, dims=("chain", "draw"), name="log_abs_det")
    if "sample_stats" in idata.children:
        idata.sample_stats["log_abs_det"] = da
    else:
        idata["sample_stats"] = xr.DataTree(xr.Dataset({"log_abs_det": da}))
    return idata
