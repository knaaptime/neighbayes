r"""The Gaussian LM tests as score tests of one model.

Every Gaussian test is a score test of the general nesting model

.. math::
    A\mathbf y = Z\delta + \mathbf u, \qquad B\mathbf u = \varepsilon,
    \qquad \varepsilon \sim N(0, \sigma^2 I),

with :math:`A = I - \rho W`, :math:`B = I - \lambda W` and :math:`Z = [X,
WX]`, whose :math:`WX` coefficients are :math:`\theta`, at a null that fixes
some of :math:`(\theta, \rho, \lambda)` at zero and fits the rest.  With
:math:`\varepsilon = B(A\mathbf y - Z\delta)`, :math:`G_A = WA^{-1}` and
:math:`G_B = WB^{-1}`, the scores are

.. math::
    g_\delta = Z^\top B^\top\varepsilon/\sigma^2, \quad
    g_\rho = -\mathrm{tr}\,G_A + (BW\mathbf y)^\top\varepsilon/\sigma^2, \quad
    g_\lambda = -\mathrm{tr}\,G_B + (W\mathbf u)^\top\varepsilon/\sigma^2, \quad
    g_{\sigma^2} = -\frac{n}{2\sigma^2} + \frac{\varepsilon^\top\varepsilon}{2\sigma^4},

and, :math:`A` and :math:`B` commuting (both are polynomials in :math:`W`), the
expected information is (Anselin 1988)

.. math::
    J_{\delta\delta} &= (BZ)^\top BZ/\sigma^2, \quad
    J_{\delta\rho} = (BZ)^\top m/\sigma^2, \quad m = BG_AZ\delta, \quad
    J_{\delta\lambda} = J_{\delta\sigma^2} = 0,\\
    J_{\rho\rho} &= \mathrm{tr}(G_A^\top G_A + G_A^2) + m^\top m/\sigma^2, \quad
    J_{\rho\lambda} = \mathrm{tr}(G_A^\top G_B + G_AG_B), \quad
    J_{\lambda\lambda} = \mathrm{tr}(G_B^\top G_B + G_B^2),\\
    J_{\rho\sigma^2} &= \mathrm{tr}\,G_A/\sigma^2, \quad
    J_{\lambda\sigma^2} = \mathrm{tr}\,G_B/\sigma^2, \quad
    J_{\sigma^2\sigma^2} = n/(2\sigma^4).

The scores are evaluated at every posterior draw of the null fit and the
information at its posterior mean.  At a draw the scores of the null's own
parameters are not zero, as they are at the restricted maximum, so a tested
score correlated with them carries their posterior spread, which an
information concentrated on them leaves out: the lag score through the part of
:math:`WZ\delta` in the span of :math:`Z` (the intercept's :math:`\beta_0 W\mathbf
1`, for a row-standardized :math:`W`), every score at a spatial null through
the spatial parameter.  Each test therefore uses the Neyman-orthogonal score
against all the parameters the null estimates, :math:`F` (Doğan, Taşpınar and
Bera 2021),

.. math::
    g^*_T = g_T - J_{TF}J_{FF}^{-1}g_F, \qquad
    J^*_{TT} = J_{TT} - J_{TF}J_{FF}^{-1}J_{FT},

which is the score at the maximum to first order, with the efficient
information.

These are the moments of a score at the true :math:`\delta`.  At its estimate the
disturbances are projected off the columns of :math:`BZ`, and a quadratic form in
them has another mean and variance: with :math:`M` that projection,
:math:`\mathbf y^\top W^\top\varepsilon/\sigma^2` at the OLS null has mean
:math:`\mathrm{tr}(MW)`, not :math:`\mathrm{tr}\,W`.  The difference grows with the
columns of :math:`X`, and a dummy for each of many groups makes the uncorrected
tests reject a true null most of the time.  The scores of :math:`\rho`,
:math:`\lambda` and the variances therefore take the mean and variance they have at
the estimate (:cite:p:`mccullagh1990SimpleMethod`), which for the parameters of the
covariance are the score and information of the restricted likelihood.  With
:math:`V` the covariance of :math:`\mathbf u`, :math:`V_j` its derivative (:math:`G_AV
+ VG_A^\top` for :math:`\rho`) and :math:`P = V^{-1} -
V^{-1}Z(Z^\top V^{-1}Z)^{-1}Z^\top V^{-1}`, the traces above become

.. math::
    \tfrac12\mathrm{tr}(V^{-1}V_j) \to \tfrac12\mathrm{tr}(PV_j), \qquad
    \tfrac12\mathrm{tr}(V^{-1}V_iV^{-1}V_j) \to \tfrac12\mathrm{tr}(PV_iPV_j).

A robust test also removes the directions :math:`R` that its
alternative leaves at zero (Bera and Yoon 1993):

.. math::
    g_{T\cdot R} = g^*_T - J^*_{TR}{J^*_{RR}}^{-1}g^*_R, \qquad
    V = J^*_{TT} - J^*_{TR}{J^*_{RR}}^{-1}J^*_{RT}.

A test robust only to parameters the null estimates is the plain test.  The
statistic is the test at the posterior-mean parameters, :math:`g^*(\bar\theta)'
V^{-1} g^*(\bar\theta)`, the analogue of the score test at the estimate: the
posterior mean of the per-draw statistic exceeds it by the score's posterior
variance in the metric of :math:`V`, which is not part of the test and
matters where :math:`V` is small (a robust test against a nearly collinear
direction).

Panels
------
A panel stacks its periods, :math:`W` acting as :math:`I_T \otimes W`.  The
fixed-effects designs are the Lee and Yu (2010) transformed likelihood, which
the demeaned data give exactly: every trace is the per-period trace times the
Jacobian multiplier (:math:`T - 1` with unit effects), time effects remove the
direction :math:`\mathbf 1` (the traces of :math:`JAJB` with :math:`J = I -
\mathbf 1\mathbf 1^\top/N`, and :math:`W` followed by the cross-sectional
demeaning), and :math:`n` is the number of transformed observations.

Random unit effects :math:`\alpha_i \sim N(0, \sigma_\alpha^2)` are integrated
out (:cite:t:`baltagi2003TestingPanel`).  The likelihood is then a product of two: the
fixed-effects likelihood of the demeaned data, :math:`T - 1` periods with
disturbance variance :math:`\sigma^2`, and a cross-section of :math:`\sqrt T`
times the unit means, where :math:`B\mathbf u` has covariance

.. math::
    \sigma^2 I + \tau BB^\top, \qquad \tau = T\sigma_\alpha^2.

The scores and information add, and :math:`\sigma_\alpha^2` is one more
parameter the null estimates.  Holding the effects at their posterior mean
instead would leave their posterior variance out of the residuals, and with it
bias the score of :math:`\sigma^2` and the information.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp

from ..._sparse_lu import CachedSparseSolver
from .core import (
    BayesianLMTestResult,
    _get_posterior_draws,
    _inverse_root,
    _lm_result,
    _resolve_X_for_beta,
    _wx_names,
)


@dataclass
class _Design:
    """The data and dimensions of a Gaussian null, cross-section or panel."""

    y: np.ndarray  # (n,)
    X: np.ndarray  # (n, k_x), the columns beta multiplies besides WX
    WX: np.ndarray  # (n, k_wx)
    durbin: bool  # whether beta covers WX
    W: sp.csr_matrix  # (N, N)
    N: int
    T: int
    m: float  # trace multiplier: the periods the Jacobian counts
    shift: float  # coefficient of the time effects' -log(1 - rho) term
    n_eff: float  # observations the variance counts
    random: bool = False  # random unit effects, integrated out
    lags: tuple[str, ...] = ()  # dynamic lag coefficients, last in X

    @property
    def time_fe(self) -> bool:
        return self.shift != 0.0

    def lag(self, v: np.ndarray, transpose: bool = False) -> np.ndarray:
        """``(I_T ⊗ W) v`` on the observation axis (last), demeaned under time effects."""
        Wm = self.W.T if transpose else self.W
        lead = v.shape[:-1]
        r = v.reshape(-1, self.N)
        out = np.asarray(Wm @ r.T).T
        if self.time_fe:
            out = out - out.mean(axis=1, keepdims=True)
        return out.reshape(*lead, self.T * self.N)

    def split(self) -> tuple[_Design, _Design]:
        """The demeaned panel, and ``sqrt(T)`` times the unit means."""

        def means(v):
            return v.reshape(self.T, self.N, *v.shape[1:]).mean(axis=0)

        def within(v):
            demeaned = v.reshape(self.T, self.N, *v.shape[1:]) - means(v)
            return demeaned.reshape(v.shape)

        def between(v):
            return np.sqrt(self.T) * means(v)

        def part(f, **dims):
            y, X, WX = f(self.y), f(self.X), f(self.WX)
            return replace(self, y=y, X=X, WX=WX, random=False, **dims)

        T, N = self.T, self.N
        return (
            part(within, m=T - 1.0, n_eff=N * (T - 1.0)),
            part(between, T=1, m=1.0, n_eff=float(N)),
        )


def _design(model, beta: np.ndarray) -> _Design:
    """The null's design; a dynamic panel's lag terms are columns of ``X``.

    A dynamic panel conditions on its first period: ``y`` and ``X`` are the
    later ``T - 1`` periods, and ``phi y_{t-1}`` (with ``theta W y_{t-1}`` in
    the dynamic SDM) are predetermined regressors.
    """
    post = model.inference_data.posterior
    dynamic = getattr(model, "_design", None) in ("dynamic", "restricted")
    if getattr(model, "_design", None) == "restricted":
        raise NotImplementedError(
            "The restricted dynamic SDM ties the lagged spillover to -rho phi; "
            "its LM tests are not derived."
        )
    if dynamic:
        y = np.asarray(model._y_dyn, dtype=np.float64)
        X_all, WX = model._X_dyn, model._WX_dyn
    else:
        y = np.asarray(model._y, dtype=np.float64)
        X_all = model._X
        WX = getattr(model, "_WX", np.empty((y.size, 0)))
    n = y.size
    WX = np.asarray(WX, dtype=np.float64)
    if WX.ndim != 2:
        WX = np.empty((n, 0))
    k_wx = WX.shape[1]
    if dynamic:
        k = X_all.shape[1]
        durbin = beta.shape[1] == k + k_wx and k_wx > 0
        X = np.asarray(X_all, dtype=np.float64)
    else:
        Zb = _resolve_X_for_beta(model, beta)
        if Zb.shape != (n, beta.shape[1]):
            raise NotImplementedError(
                f"The Gaussian LM tests need beta over X or [X, WX]; "
                f"{type(model).__name__}'s posterior has {beta.shape[1]} "
                "coefficients."
            )
        durbin = k_wx > 0 and np.array_equal(Zb[:, Zb.shape[1] - k_wx :], WX)
        X = Zb[:, : Zb.shape[1] - k_wx] if durbin else Zb
    W = sp.csr_matrix(model._W_sparse, dtype=np.float64)
    lags: tuple[str, ...] = ()
    panel = getattr(model, "_is_panel", False) is True
    if dynamic:
        N = int(model._N)
        T = n // N
        m, shift, n_eff = float(T), 0.0, float(n)
        lags = ("phi",) + (("theta",) if "theta" in post else ())
        cols = [model._y_lag] + ([model._Wy_lag] if "theta" in post else [])
        X = np.hstack([X, np.column_stack(cols)])
    elif panel:
        N, T = int(model._N), int(model._T)
        m, shift = float(model._jacobian_T), float(model._jacobian_shift)
        n_eff = float(model._n_effective)
    else:
        N, T, m, shift, n_eff = n, 1, 1.0, 0.0, float(n)
    if N * T != n or W.shape != (N, N):
        raise NotImplementedError(
            f"The Gaussian LM tests need a static design; {type(model).__name__} "
            f"has {n} observations and a {W.shape[0]}-unit W."
        )
    return _Design(
        y,
        np.ascontiguousarray(X),
        WX,
        durbin,
        W,
        N,
        T,
        m,
        shift,
        n_eff,
        random=panel and not dynamic and "unit_effect_sd" in post,
        lags=lags,
    )


def resolvent_traces(W, r: float) -> dict:
    r"""Exact traces of :math:`G = (I - rW)^{-1}W` and its products with :math:`W`.

    Returns ``tr_G``, ``tr_G2`` (:math:`\mathrm{tr}\,G^2`), ``tr_GtG``
    (:math:`\|G\|_F^2`), ``tr_WG`` and ``tr_WtG``.  One sparse factorization of
    :math:`I - rW` is reused for chunked column solves :math:`G_{:,J} =
    (I - rW)^{-1}W_{:,J}`, so the traces are exact and eigenvalue-free (an
    eigendecomposition gives the transpose traces only for a normal
    :math:`W`, which a row-standardized one generally is not).
    """
    W = sp.csr_matrix(W)
    n = W.shape[0]
    W_csc = W.tocsc()
    solve = CachedSparseSolver([W_csc], n).factorize([-r]).solve_factored
    out = dict.fromkeys(("tr_G", "tr_G2", "tr_GtG", "tr_WG", "tr_WtG"), 0.0)
    chunk = max(1, min(512, n))
    for j0 in range(0, n, chunk):
        j1 = min(j0 + chunk, n)
        diag = (j0 + np.arange(j1 - j0), np.arange(j1 - j0))
        Wc = W_csc[:, j0:j1].toarray()
        Gc = solve(Wc)
        WGc = np.asarray(W @ Gc)
        out["tr_G"] += float(Gc[diag].sum())
        out["tr_GtG"] += float(np.sum(Gc * Gc))
        out["tr_WtG"] += float(np.sum(Wc * Gc))
        out["tr_WG"] += float(WGc[diag].sum())
        out["tr_G2"] += float(solve(WGc)[diag].sum())
    return out


def _traces(W, r: float, time_fe: bool) -> dict:
    r"""The traces of :func:`resolvent_traces` (``G = W`` at ``r = 0``).

    Under time effects each :math:`\mathrm{tr}(AB)` is :math:`\mathrm{tr}(JAJB)
    = \mathrm{tr}(AB) - (\mathbf 1^\top AB\mathbf 1 + \mathbf 1^\top BA\mathbf
    1)/N + (\mathbf 1^\top A\mathbf 1)(\mathbf 1^\top B\mathbf 1)/N^2` and
    :math:`\mathrm{tr}\,G` is :math:`\mathrm{tr}(JG)`.
    """
    W = sp.csr_matrix(W)
    n = W.shape[0]
    if r == 0.0:
        tr_W2 = float(W.multiply(W.T).sum())
        tr_WtW = float(W.multiply(W).sum())
        out = {
            "tr_G": float(W.diagonal().sum()),
            "tr_G2": tr_W2,
            "tr_GtG": tr_WtW,
            "tr_WG": tr_W2,
            "tr_WtG": tr_WtW,
        }
    else:
        out = resolvent_traces(W, r)
    if not time_fe:
        return out
    one = np.ones(n)
    w1, wt1 = np.asarray(W @ one), np.asarray(W.T @ one)
    if r == 0.0:
        g1, gt1 = w1, wt1
    else:
        lu = CachedSparseSolver([W], n)
        g1 = lu.solve([-r], w1)
        gt1 = np.asarray(W.T @ lu.solve([-r], one, transpose=True))
    s_g, s_w = float(g1.sum()), float(w1.sum())

    def jj(tr_AB, A1, At1, B1, Bt1, sA, sB):
        return tr_AB - (At1 @ B1 + Bt1 @ A1) / n + sA * sB / n**2

    return {
        "tr_G": out["tr_G"] - s_g / n,
        "tr_G2": jj(out["tr_G2"], g1, gt1, g1, gt1, s_g, s_g),
        "tr_GtG": jj(out["tr_GtG"], gt1, g1, g1, gt1, s_g, s_g),
        "tr_WG": jj(out["tr_WG"], w1, wt1, g1, gt1, s_w, s_g),
        "tr_WtG": jj(out["tr_WtG"], wt1, w1, g1, gt1, s_w, s_g),
    }


@dataclass
class _Parameters:
    """The null's parameters: a row per draw, and a last row at the posterior mean."""

    delta: np.ndarray  # (D + 1, p_z)
    rho: np.ndarray
    lam: np.ndarray
    sigma2: np.ndarray
    tau: np.ndarray | None = None  # T times the random effects' variance


def _sample_scores(d: _Design, par: _Parameters, logdet_gradient):
    r"""Scores and information of a sample with disturbance variance :math:`\sigma^2 I`.

    The scores have a row per row of ``par``, the information is at its last,
    and the order is ``delta``, ``rho``, ``lam``, ``sigma2``.
    """
    y, W = d.y, d.W
    delta, rho, lam, sigma2 = par.delta, par.rho, par.lam, par.sigma2
    r_bar, l_bar, s2 = float(rho[-1]), float(lam[-1]), float(sigma2[-1])
    Z = np.hstack([d.X, d.WX])
    p_z = Z.shape[1]
    Wy = d.lag(y)
    WWy = d.lag(Wy)
    u = y[None, :] - rho[:, None] * Wy[None, :] - delta @ Z.T
    Wu = d.lag(u)
    eps = u - lam[:, None] * Wu
    Bt_eps = eps - lam[:, None] * d.lag(eps, transpose=True)

    def jacobian_trace(r):
        """``-d/dr`` of the Jacobian ``m log|I - rW| - shift log(1 - r)``."""
        if not r.any():  # no logdet needed: m tr(W) - shift
            return d.m * float(W.diagonal().sum()) - d.shift
        return -d.m * logdet_gradient(r) - d.shift / (1.0 - r)

    BWy = Wy[None, :] - lam[:, None] * WWy[None, :]
    scores = np.column_stack(
        [
            Bt_eps @ Z / sigma2[:, None],
            np.sum(BWy * eps, axis=1) / sigma2 - jacobian_trace(rho),
            np.sum(Wu * eps, axis=1) / sigma2 - jacobian_trace(lam),
            np.sum(eps * eps, axis=1) / (2.0 * sigma2**2) - d.n_eff / (2.0 * sigma2),
        ]
    )

    def B(v):
        return v - l_bar * d.lag(v)

    BZ = B(Z.T).T
    mean_y = Z @ delta[-1]
    if r_bar:
        lu = CachedSparseSolver([W], d.N)
        mean_y = lu.solve([-r_bar], mean_y.reshape(d.T, d.N).T).T.reshape(-1)
    mvec = B(d.lag(mean_y))
    tA = _traces(W, r_bar, d.time_fe)
    tB = tA if l_bar == r_bar else _traces(W, l_bar, d.time_fe)
    tAB = tA if r_bar else tB
    J = np.zeros((p_z + 3, p_z + 3))
    i_rho, i_lam, i_s2 = p_z, p_z + 1, p_z + 2
    J[:p_z, :p_z] = BZ.T @ BZ / s2
    J[:p_z, i_rho] = BZ.T @ mvec / s2
    J[i_rho, i_rho] = d.m * (tA["tr_GtG"] + tA["tr_G2"]) + mvec @ mvec / s2
    J[i_rho, i_lam] = d.m * (tAB["tr_WtG"] + tAB["tr_WG"])
    J[i_lam, i_lam] = d.m * (tB["tr_GtG"] + tB["tr_G2"])
    J[i_rho, i_s2] = d.m * tA["tr_G"] / s2
    J[i_lam, i_s2] = d.m * tB["tr_G"] / s2
    J[i_s2, i_s2] = d.n_eff / (2.0 * s2**2)
    return scores, np.triu(J) + np.triu(J, 1).T


def _unit_mean_scores(d: _Design, par: _Parameters, logdet_gradient):
    r"""Scores and information of a cross-section whose :math:`B\mathbf u` has
    covariance :math:`\sigma^2 I + \tau BB^\top`, with :math:`\tau` last in the order.

    With :math:`B = I` the disturbances are independent, of variance
    :math:`\sigma^2 + \tau`, and only the share :math:`\sigma^2 / (\sigma^2 +
    \tau)` of it moves with :math:`\lambda`.
    """
    if par.lam.any():
        return (
            _filtered_mean_scores(d, par, logdet_gradient),
            _filtered_mean_information(d, par),
        )
    total = par.sigma2 + par.tau
    share = par.sigma2 / total
    g, J = _sample_scores(d, replace(par, sigma2=total), logdet_gradient)
    g[:, -2] *= share
    g = np.column_stack([g, g[:, -1]])
    chain = np.eye(J.shape[0] + 1, J.shape[0])
    chain[-3, -2] = share[-1]
    chain[-1, -1] = 1.0
    return g, chain @ J @ chain.T


class _Shrinkage:
    r"""Solves with :math:`I + \theta BB^\top`, :math:`\theta = \tau/\sigma^2`.

    :math:`P = (I + \theta BB^\top)^{-1}` is :math:`(1 - s)(I - s\lambda(W +
    W^\top) + s\lambda^2 WW^\top)^{-1}` at :math:`s = \theta/(1 + \theta)`, a
    sparse matrix on one pattern for every :math:`(\lambda, s)`.
    """

    def __init__(self, W: sp.csr_matrix):
        self.W, self.n = W, W.shape[0]
        self._lu = CachedSparseSolver([W + W.T, W @ W.T], self.n)

    def at(self, lam: float, s: float) -> _Shrinkage:
        self.lam, self.s = lam, s
        self._lu.factorize([-s * lam, s * lam**2])
        return self

    def __call__(self, V: np.ndarray) -> np.ndarray:
        """``P V``."""
        return (1.0 - self.s) * self._lu.solve_factored(V)

    def B(self, V, transpose: bool = False):
        return V - self.lam * ((self.W.T if transpose else self.W) @ V)

    def chunks(self):
        """Columns of the identity, a block at a time."""
        eye = sp.identity(self.n, format="csc")
        width = max(1, min(512, self.n))
        for j in range(0, self.n, width):
            yield eye[:, j : j + width]


def _lagrange(x: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """``m`` Chebyshev nodes over the range of ``x``, and their weights at each ``x``."""
    from numpy.polynomial import chebyshev

    mid, half = (x.max() + x.min()) / 2.0, (x.max() - x.min()) / 2.0
    if half < 1e-12:
        return np.array([mid]), np.ones((x.size, 1))
    nodes = chebyshev.chebpts1(m)
    basis = chebyshev.chebvander((x - mid) / half, m - 1)
    at_nodes = chebyshev.chebvander(nodes, m - 1)
    return mid + half * nodes, np.linalg.solve(at_nodes.T, basis.T).T


#: Nodes a parameter has in the grid :func:`_filtered_mean_scores` interpolates on.
_GRID = 5


def _filtered_mean_scores(d: _Design, par: _Parameters, logdet_gradient):
    r"""The scores of :func:`_unit_mean_scores` at :math:`\rho = 0`, any :math:`\lambda`.

    With :math:`S = \sigma^2 I + \tau BB^\top` and :math:`r = S^{-1}B\mathbf u`,

    .. math::
        g_\delta &= (BZ)^\top r, \qquad
        g_\rho = -\mathrm{tr}\,W + (BW\mathbf y)^\top r, \\
        g_\lambda &= -\mathrm{tr}\,G_B + (W\mathbf u)^\top r
            + \tau\,(\mathrm{tr}\,S^{-1}WB^\top - r^\top WB^\top r), \\
        g_{\sigma^2} &= (r^\top r - \mathrm{tr}\,S^{-1})/2, \qquad
        g_\tau = (r^\top BB^\top r - \mathrm{tr}\,S^{-1}BB^\top)/2.

    The traces take ``N`` solves at each :math:`(\lambda, \theta)`.  At the
    posterior mean, where the statistic is, they are exact.  At the draws every
    term is interpolated from a grid over the draws' range, in which it is
    analytic.
    """
    W = d.W
    P = _Shrinkage(W)
    U = np.column_stack([d.y, d.X, d.WX])
    WU, Wy = W @ U, W @ d.y
    c = np.column_stack([np.ones(par.lam.size), -par.delta])  # u = U c
    s2, tau = par.sigma2, par.tau
    s = tau / (s2 + tau)

    def terms(lam, s, c):
        """Each row's quadratic forms in ``u``, then the three traces of ``P``."""
        P.at(lam, s)
        B_U = P.B(U)
        R = P(B_U)
        BtR = P.B(R, transpose=True)
        traces = np.zeros(3)
        for eye in P.chunks():
            col = P(eye.toarray())
            Bt = P.B(eye, transpose=True)
            for k, M in enumerate((eye, P.B(Bt), W @ Bt)):  # I, BB', WB'
                traces[k] += float(sp.csc_matrix(M).multiply(col).sum())
        forms = [
            c @ np.column_stack([B_U[:, 1:], P.B(Wy)]).T.dot(R).T,
            *(
                np.einsum("di,ij,dj->d", c, M, c)
                for M in (WU.T @ R, R.T @ R, BtR.T @ BtR, (W.T @ R).T @ BtR)
            ),
        ]
        return np.column_stack([*forms, np.tile(traces, (c.shape[0], 1))])

    lam_nodes, lam_weights = _lagrange(par.lam[:-1], _GRID)
    s_nodes, s_weights = _lagrange(s[:-1], _GRID)
    values = terms(par.lam[-1], s[-1], c[-1:])
    draws = np.zeros((c.shape[0] - 1, values.shape[1]))
    for i, lam_i in enumerate(lam_nodes):
        for j, s_j in enumerate(s_nodes):
            weight = lam_weights[:, i] * s_weights[:, j]
            draws += weight[:, None] * terms(lam_i, s_j, c[:-1])
    linear, wu, rr, bb, wb, tr_P, tr_PBB, tr_PWB = np.split(
        np.vstack([draws, values]), np.arange(-7, 0), axis=1
    )
    s2, tau = s2[:, None], tau[:, None]
    linear = linear / s2
    linear[:, -1] -= float(W.diagonal().sum())
    return np.hstack(
        [
            linear,
            logdet_gradient(par.lam)[:, None]
            + wu / s2
            + tau * (tr_PWB / s2 - wb / s2**2),
            (rr / s2 - tr_P) / (2.0 * s2),
            (bb / s2 - tr_PBB) / (2.0 * s2),
        ]
    )


def _filtered_mean_information(d: _Design, par: _Parameters) -> np.ndarray:
    r"""The information of :func:`_filtered_mean_scores` at the posterior mean.

    The covariance's derivatives, in the coordinates of :math:`B\mathbf u` and
    premultiplied by :math:`S^{-1}`, are :math:`P(G_B + G_B^\top)` for
    :math:`\lambda`, :math:`P/\sigma^2` for :math:`\sigma^2` and
    :math:`PBB^\top/\sigma^2` for :math:`\tau`; the information of two of them
    is half the trace of their product.  Every trace comes from solves on the
    columns of the identity.
    """
    W = d.W
    lam, s2, tau = (float(v[-1]) for v in (par.lam, par.sigma2, par.tau))
    theta = tau / s2
    P = _Shrinkage(W).at(lam, tau / (s2 + tau))
    solve_B = CachedSparseSolver([W], d.N).factorize([-lam]).solve_factored
    Z = np.hstack([d.X, d.WX])
    BZm = P.B(np.column_stack([Z, W @ (Z @ par.delta[-1])]))  # [BZ, m]
    p_z = Z.shape[1]
    J = np.zeros((p_z + 4, p_z + 4))
    J[: p_z + 1, : p_z + 1] = BZm.T @ P(BZm) / s2
    # The traces of the rho, lam, sigma2, tau block, before its powers of s2.
    t = np.zeros((4, 4))
    t[0, 0] = float(W.multiply(W.T).sum())
    for eye in P.chunks():
        E = eye.toarray()
        PE = P(E)
        CE = P.B(P.B(PE, transpose=True))  # BB'P
        WE, WtE = W @ E, W.T @ E
        PG = P(solve_B(WE))  # P G_B
        GP = solve_B(W @ PE)  # G_B P
        BBWt = P.B(P.B(WtE, transpose=True))
        t[0, 0] += np.sum((W.T @ PE) * (WtE + theta * BBWt))
        t[0, 1] += np.sum(WE * PG) + np.sum(WtE * GP)
        t[0, 2] += np.sum(PE * WE)
        t[0, 3] += np.sum(CE * WE)
        t[1, 1] += np.sum(PE * solve_B(W @ PG)) + np.sum(PG * GP)
        t[1, 2] += np.sum(PE * PG)
        t[1, 3] += np.sum(CE * PG)
        t[2, 2] += np.sum(PE * PE) / 2.0
        t[2, 3] += np.sum(PE * CE) / 2.0
        t[3, 3] += np.sum(CE * CE) / 2.0
    scale = np.array([1.0, 1.0, 1.0 / s2, 1.0 / s2])
    J[p_z:, p_z:] += np.triu(t) * np.outer(scale, scale)
    return np.triu(J) + np.triu(J, 1).T


def _estimation(parts, par: _Parameters, J: np.ndarray, free: np.ndarray):
    r"""What estimating :math:`\delta` takes from the scores' mean and information.

    ``parts`` are the independent samples of the null, each with whether its
    disturbances carry the random effects, ``J`` their information and ``free`` the
    coefficients the null estimates.  Returned for ``rho``, ``lam``, ``sigma2`` and,
    with random effects, ``tau``: :math:`\tfrac12\mathrm{tr}(V^{-1}V_j) -
    \tfrac12\mathrm{tr}(PV_j)`, and the same difference in the information, at the
    posterior mean.

    With :math:`S` the covariance of :math:`B\mathbf u`, :math:`S_j` its
    derivative and :math:`Q = BZR` for the root :math:`RR^\top = (Z^\top
    V^{-1}Z)^{-1}`, they are :math:`\tfrac12\mathrm{tr}\,A_j` and
    :math:`\mathrm{tr}(Q^\top S^{-1}S_iS^{-1}S_jS^{-1}Q) -
    \tfrac12\mathrm{tr}(A_iA_j)`, with :math:`A_j = Q^\top S^{-1}S_jS^{-1}Q`.
    """
    root = _inverse_root(J[np.ix_(free, free)])
    rho, lam, s2 = (float(v[-1]) for v in (par.rho, par.lam, par.sigma2))
    q, k = 3 + (par.tau is not None), root.shape[1]
    A, E = np.zeros((q, k, k)), np.zeros((q, q))
    for d, random in parts:
        tau = float(par.tau[-1]) if random else 0.0
        P = _Shrinkage(d.W).at(lam, tau / (s2 + tau)) if tau and lam else None

        def G(v, r, transpose=False, d=d):
            """``W(I - rW)^{-1} v`` or its transpose, on the observation axis."""
            if r:
                lu = CachedSparseSolver([d.W], d.N).factorize([-r])
                v = lu.solve_factored(v.reshape(-1, d.N).T, transpose).T.reshape(
                    v.shape
                )
            return d.lag(v, transpose)

        def BBt(v, d=d):
            v = v - lam * d.lag(v, transpose=True)
            return v - lam * d.lag(v)

        def S_inv(v, P=P, tau=tau):
            return v / (s2 + tau) if P is None else P(v.T).T / s2

        Q = (np.hstack([d.X, d.WX])[:, free] @ root).T  # (k, n)
        Q = Q - lam * d.lag(Q)
        SQ = S_inv(Q)
        Gt = G(SQ, rho, transpose=True)
        S_Q = [
            G(Q, rho) + s2 * Gt + (tau * BBt(Gt) if tau else 0.0),
            s2 * (G(SQ, lam) + G(SQ, lam, transpose=True)),
            SQ,
        ]
        if q == 4:
            S_Q.append(BBt(SQ) if random else np.zeros_like(SQ))
        for j, v in enumerate(S_Q):
            A[j] += SQ @ v.T
            Sv = S_inv(v)
            E[:, j] += [np.sum(u * Sv) for u in S_Q]
    return np.trace(A, axis1=1, axis2=2) / 2.0, E - np.einsum("iab,jba->ij", A, A) / 2.0


@dataclass
class GaussianScores:
    """Per-draw scores and posterior-mean information of one Gaussian null fit.

    The parameter order is ``delta`` (``k_x`` columns of ``X``, then ``k_wx``
    of ``WX``), ``rho``, ``lam``, ``sigma2``, and with random unit effects
    ``tau``, ``T`` times their variance; ``free`` indexes the ones the null
    estimates.  ``scores`` and ``info`` are the likelihood's; a test adds ``shift``
    to the first and takes ``lost`` from the second, for the estimation of
    ``delta`` (:func:`_estimation`).
    """

    k_x: int
    k_wx: int
    free: np.ndarray
    scores: np.ndarray  # (draws, p)
    info: np.ndarray  # (p, p)
    score_bar: np.ndarray  # (p,), at the posterior-mean parameters
    wx_scale: np.ndarray  # (k_wx,), sd(WX_k) / sd(WX beta)
    shift: np.ndarray  # (p,)
    lost: np.ndarray  # (p, p)

    def index(self, name: str) -> list[int]:
        p = self.k_x + self.k_wx
        return {
            "theta": list(range(self.k_x, p)),
            "rho": [p],
            "lam": [p + 1],
        }[name]


_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def gaussian_scores(model) -> GaussianScores:
    """Scores and information of a fitted Gaussian null, computed once per posterior.

    The null is read from the posterior: ``rho`` or ``lam`` present means the
    null estimates it, ``beta`` covering ``[X, WX]`` that it estimates
    ``theta``, and ``unit_effect_sd`` that it has random unit effects.
    """
    idata = model.inference_data
    cached = _CACHE.get(model)
    if cached is not None and cached[0] is idata:
        return cached[1]

    post = idata.posterior
    has_rho, has_lam = "rho" in post, "lam" in post
    if has_rho and has_lam:
        raise NotImplementedError(
            "The Gaussian LM tests take a null with one spatial parameter."
        )
    if "unit_effect_lam" in post:
        raise NotImplementedError(
            "LM tests under spatial unit effects (unit_effects='spatial' or "
            "'double') are not derived; fit unit_effects='random' or 'fixed'."
        )
    if "time_effect" in post:
        raise NotImplementedError(
            "LM tests under random unit effects with time effects are not "
            "derived; fit unit_effects='fixed' with time_effects=True."
        )

    def draws(name):
        """The scalar's draws, zero when the null fixes it."""
        if name not in post:
            return np.zeros(D)
        return _get_posterior_draws(idata, name).reshape(-1)

    def with_mean(v):
        return np.concatenate([v, v.mean(axis=0, keepdims=True)])

    beta = _get_posterior_draws(idata, "beta")
    d = _design(model, beta)
    D = beta.shape[0]
    k_x, k_wx = d.X.shape[1], d.WX.shape[1]
    k_b = k_x - len(d.lags)  # the columns of X that beta multiplies
    lags = [draws(name)[:, None] for name in d.lags]
    wx = beta[:, k_b:] if d.durbin else np.zeros((D, k_wx))
    par = _Parameters(
        delta=with_mean(np.hstack([beta[:, :k_b], *lags, wx])),
        rho=with_mean(draws("rho")),
        lam=with_mean(draws("lam")),
        sigma2=with_mean(draws("sigma") ** 2),
    )
    if d.random:
        par.tau = d.T * with_mean(draws("unit_effect_sd") ** 2)
        within, means = d.split()
        scores, J = _unit_mean_scores(means, par, model._logdet_gradient)
        g, J_within = _sample_scores(within, par, model._logdet_gradient)
        scores[:, :-1] += g
        J[:-1, :-1] += J_within
        parts = [(within, False), (means, True)]
    else:
        scores, J = _sample_scores(d, par, model._logdet_gradient)
        parts = [(d, False)]

    p_z = k_x + k_wx
    fixed = set() if d.durbin else set(range(k_x, p_z))
    fixed |= (set() if has_rho else {p_z}) | (set() if has_lam else {p_z + 1})
    free = np.array([i for i in range(J.shape[0]) if i not in fixed])
    wx_scale = d.WX.std(axis=0) / np.std(d.lag(d.X @ par.delta[-1, :k_x]))
    shift, lost = np.zeros(J.shape[0]), np.zeros_like(J)
    shift[p_z:], lost[p_z:, p_z:] = _estimation(parts, par, J, free[free < p_z])
    out = GaussianScores(
        k_x, k_wx, free, scores[:-1], J, scores[-1], wx_scale, shift, lost
    )
    _CACHE[model] = (idata, out)
    return out


def efficient_lm(
    g: np.ndarray,
    J: np.ndarray,
    free,
    T: list[int],
    R: list[int],
    coefs: tuple[str, ...],
    *,
    test_type: str,
    size_scale: np.ndarray | None = None,
    details: dict | None = None,
) -> BayesianLMTestResult:
    """The test of the coefficients ``T``, named ``coefs``, from the null's scores.

    ``g`` holds one row per draw and a last row at the posterior-mean
    parameters, ``J`` the information there; ``free`` indexes the
    parameters the null estimates and ``R`` those the test is robust to.
    """
    F = np.asarray(free)
    R_F = _inverse_root(J[np.ix_(F, F)])

    def orth(S, U):
        """Scores of ``S`` and their information with ``U``, net of ``F``."""
        B_S, B_U = R_F.T @ J[np.ix_(F, S)], R_F.T @ J[np.ix_(F, U)]
        return g[:, S] - (g[:, F] @ R_F) @ B_S, J[np.ix_(S, U)] - B_S.T @ B_U

    g_T, V = orth(T, T)
    if R:
        g_R, J_RR = orth(R, R)
        _, J_TR = orth(T, R)
        R_R = _inverse_root(J_RR, np.diag(J)[R], tol=1e-8)
        B = R_R.T @ J_TR.T
        g_T, V = g_T - (g_R @ R_R) @ B, V - B.T @ B
    return _lm_result(
        g_T,
        V,
        coefs,
        test_type=test_type,
        total=np.diag(J)[T],
        size_scale=size_scale,
        details=details,
    )


def orthogonal_lm(
    model,
    tested: tuple[str, ...],
    robust: tuple[str, ...] = (),
    *,
    test_type: str,
    details: dict | None = None,
) -> BayesianLMTestResult:
    """The efficient (and robust) score test of a Gaussian fit.

    ``tested`` and ``robust`` name directions among ``"theta"`` (the ``WX``
    block), ``"rho"`` and ``"lam"``.
    """
    gs = gaussian_scores(model)
    free = set(gs.free.tolist())
    T = [i for name in tested for i in gs.index(name)]
    if not T:
        raise ValueError(
            "Model has no WX columns. The WX test requires at least one "
            "spatially lagged covariate. Ensure the model was constructed "
            "with a W matrix and durbin_vars."
        )
    if free & set(T):
        raise ValueError(
            f"{test_type} tests {', '.join(tested)} = 0, which "
            f"{type(model).__name__} estimates."
        )
    # A direction the null estimates is already orthogonalized away.
    R = [i for name in robust for i in gs.index(name) if i not in free]
    coefs, scale = [], []
    for name in tested:
        wx = name == "theta"
        coefs += _wx_names(model) if wx else [name]
        scale += list(gs.wx_scale) if wx else [1.0]
    g = np.vstack([gs.scores, gs.score_bar])
    return efficient_lm(
        g + gs.shift,
        gs.info - gs.lost,
        gs.free,
        T,
        R,
        tuple(coefs),
        test_type=test_type,
        size_scale=np.array(scale),
        details=details,
    )
