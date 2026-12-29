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

Random unit effects, independent or with a SAR of their own, :math:`\alpha =
\kappa W\alpha + \mathbf v` with :math:`v_i \sim N(0, \sigma_\alpha^2)`, are
integrated out (:cite:t:`baltagi2003TestingPanel`).  The likelihood is then a product
of two: the fixed-effects likelihood of the demeaned data, :math:`T - 1` periods with
disturbance variance :math:`\sigma^2`, and a cross-section of :math:`\sqrt T`
times the unit means, whose disturbances have covariance

.. math::
    \sigma^2(B^\top B)^{-1} + \tau(C^\top C)^{-1}, \qquad
    \tau = T\sigma_\alpha^2, \quad C = I - \kappa W.

The scores and information add, and :math:`\tau` and :math:`\kappa` are parameters
the null estimates.  Holding the effects at their posterior mean instead would leave
their posterior variance out of the residuals, and with it bias the score of
:math:`\sigma^2` and the information.  The unit means that ``mundlak`` adds are
columns of :math:`X`, and so are the period dummies of time effects beside random
ones.  Their part of :math:`\rho`'s Jacobian is the correction for estimating
:math:`\delta`, above.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp

from ..._logdet._flow_aaa import spectral_interval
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
    period_dummies: bool = False  # time effects beside them, last in X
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
    """The null's design.

    A dynamic panel's lag terms are columns of ``X``, and so are the dummies of time
    effects beside random unit effects.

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
    random = panel and not dynamic and "unit_effect_sd" in post
    period_dummies = random and "time_effect" in post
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
        if period_dummies:  # parameters, not a transformation of the data
            X, shift = np.hstack([X, model._D_tau]), 0.0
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
        random=random,
        period_dummies=period_dummies,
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
    kappa: np.ndarray | None = None  # the parameter of the effects' own SAR

    def draws(self) -> _Parameters:
        """Without the last row."""
        rows = {k: None if v is None else v[:-1] for k, v in vars(self).items()}
        return _Parameters(**rows)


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


class _Covariance:
    r"""The covariance of :math:`M\mathbf u` at one value of the parameters.

    With unit effects of covariance :math:`\sigma_\alpha^2(C^\top C)^{-1}`, :math:`C =
    I - \kappa W`, the disturbances of ``d`` have covariance
    :math:`V = \sigma^2(B^\top B)^{-1} + \tau(C^\top C)^{-1}`.  Everything here is a
    polynomial in :math:`W` or its transpose, so :math:`M = CB` gives

    .. math::
        K = MVM^\top = \sigma^2CC^\top + \tau BB^\top,

    a sparse matrix.  Vectors run over the observations on their last axis.
    Without effects (``tau`` zero) :math:`C = I` and :math:`K = \sigma^2I`.
    """

    def __init__(self, d: _Design, par: _Parameters, effects: bool):
        self.d, self.effects = d, effects
        self.rho, self.lam, self.s2 = (
            float(v[-1]) for v in (par.rho, par.lam, par.sigma2)
        )
        self.tau = float(par.tau[-1]) if effects else 0.0
        self.spatial = effects and par.kappa is not None
        self.kappa = float(par.kappa[-1]) if self.spatial else 0.0
        a, v = _mixture(self.lam, self.kappa, self.s2, self.tau)[:2]
        self._K = None
        if self.tau and (a or v):
            self._K = _mixture_solver(d.W).factorize([-a, a * a + v])
        self._resolvents = {
            r: CachedSparseSolver([d.W], d.N).factorize([-r])
            for r in {self.rho, self.lam, self.kappa} - {0.0}
        }

    @property
    def diagonal(self) -> bool:
        """Whether nothing here takes a solve."""
        return self._K is None and not self._resolvents

    def _by_unit(self, f, v):
        """``f`` applied to the columns of ``v`` laid out with a row per unit."""
        return f(v.reshape(-1, self.d.N).T).T.reshape(v.shape)

    def lag(self, v, transpose: bool = False):
        if sp.issparse(v):
            return ((self.d.W.T if transpose else self.d.W) @ v.T).T
        return self.d.lag(v, transpose)

    def _filter(self, r, v, transpose: bool = False):
        return v - r * self.lag(v, transpose) if r else v

    def _square(self, r, v):
        """``(I - rW)(I - rW)' v``."""
        return self._filter(r, self._filter(r, v, transpose=True))

    def resolvent(self, r, v, transpose: bool = False):
        """``W(I - rW)^{-1} v`` or its transpose."""
        if r:
            lu = self._resolvents[r]
            v = self._by_unit(lambda x: lu.solve_factored(x, transpose), v)
        return self.lag(v, transpose)

    def root(self, v):
        """``M v``."""
        return self._filter(self.kappa, self._filter(self.lam, v))

    def solve(self, v):
        """``K^{-1} v``."""
        v = v / (self.s2 + self.tau)
        return v if self._K is None else self._by_unit(self._K.solve_factored, v)

    def derivatives(self, v) -> list:
        r""":math:`K_jv` for ``rho``, ``lam``, ``sigma2`` and the effects' parameters.

        :math:`K_j = MV_jM^\top`, with :math:`V_\rho = G_AV + VG_A^\top` the derivative
        of the covariance of :math:`\mathbf y`.
        """

        def spread(r, square, scale):
            """``scale (G H + H G') v``, ``G`` the resolvent at ``r``, ``H`` ``square``."""
            Gt = square(self.resolvent(r, v, transpose=True))
            return scale * (self.resolvent(r, square(v)) + Gt)

        def CC(x):
            return self._square(self.kappa, x)

        def BB(x):
            return self._square(self.lam, x)

        def K(x):
            return self.s2 * CC(x) + self.tau * BB(x)

        out = [spread(self.rho, K, 1.0), spread(self.lam, CC, self.s2), CC(v)]
        if self.effects:
            out.append(BB(v))
        if self.spatial:
            out.append(spread(self.kappa, BB, self.tau))
        return out


def _mixture(lam, kappa, s2, tau):
    r"""``(a, v)`` with :math:`K/(\sigma^2 + \tau) = (I - aW)(I - aW)^\top + vWW^\top`,
    and their derivatives in ``lam``, ``sigma2``, ``tau`` and ``kappa``.

    They are the mean and variance of :math:`\lambda` and :math:`\kappa` under the
    weights :math:`s = \tau/(\sigma^2 + \tau)` and :math:`1 - s`, so two numbers give
    :math:`K` up to scale and it is positive definite for every :math:`v \ge 0`.
    """
    total = s2 + tau
    s, gap = tau / total, lam - kappa
    a, v = kappa + s * gap, s * (1.0 - s) * gap**2
    a_s, v_s = gap, (1.0 - 2.0 * s) * gap**2
    v_gap = 2.0 * s * (1.0 - s) * gap
    slopes = [
        (s, v_gap),
        (-a_s * s / total, -v_s * s / total),
        (a_s * (1.0 - s) / total, v_s * (1.0 - s) / total),
        (1.0 - s, -v_gap),
    ]
    return a, v, slopes


def _mixture_solver(W) -> CachedSparseSolver:
    return CachedSparseSolver([W + W.T, W @ W.T], W.shape[0])


def _dot(A, B) -> float:
    return float(A.multiply(B).sum() if sp.issparse(A) else np.vdot(A, B))


def _unit_mean_information(d: _Design, par: _Parameters):
    r"""Score and information at the posterior mean of the unit means' likelihood.

    In the coordinates of :math:`M\mathbf u` (:class:`_Covariance`), with :math:`r =
    K^{-1}M\mathbf u`, the score of a covariance parameter is :math:`(r^\top K_jr -
    \mathrm{tr}\,K^{-1}K_j)/2`, that of :math:`\rho` has :math:`(MW\mathbf y)^\top r`
    for its first term, and the information of two of them is
    :math:`\tfrac12\mathrm{tr}(K^{-1}K_iK^{-1}K_j)`.  The traces are exact, from solves
    on the columns of the identity.
    """
    K = _Covariance(d, par, effects=True)
    delta = par.delta[-1]
    Z = np.hstack([d.X, d.WX]).T
    r = K.solve(K.root(d.y - K.rho * d.lag(d.y) - delta @ Z))
    MZ = K.root(np.vstack([Z, K.resolvent(K.rho, delta @ Z)]))
    K_r = K.derivatives(r)
    p, q = Z.shape[0], len(K_r)
    traces, t = np.zeros(q), np.zeros((q, q))
    eye = sp.identity(d.N, format="csr")
    width = d.N if K.diagonal else 512
    for j in range(0, d.N, width):
        E = eye[j : j + width]
        E = E if K.diagonal else E.toarray()
        left = [K.solve(v) for v in K.derivatives(E)]
        right = K.derivatives(K.solve(E))
        traces += [_dot(E, v) for v in left]
        t += [[_dot(u, v) for v in right] for u in left]
    forms = np.array([r @ v for v in K_r])
    score = np.r_[MZ[:p] @ r, (forms - traces) / 2.0]
    score[p] = K.root(d.lag(d.y)) @ r - traces[0] / 2.0
    J = np.zeros((p + q, p + q))
    J[: p + 1, : p + 1] = MZ @ K.solve(MZ).T
    J[p:, p:] += t / 2.0
    return score, J


class _Plane:
    r"""Coordinates in which :math:`K` of a pair ``(a, v)`` interpolates well.

    ``(a, v)`` is the point :math:`\zeta = a + i\sqrt v`, and :math:`\log|K|` and
    :math:`K^{-1}` are singular where it reaches the reciprocal of an eigenvalue of
    :math:`W`.  The nearest are ``lo`` and ``hi``, where draws of a parameter that the
    data say little about pile up.  The map :math:`\xi = \tfrac12\log\frac{\zeta -
    lo}{hi - \zeta}` sends both to infinity; the coordinates are ``x``, its real part,
    and ``t``, the square of its imaginary part.
    """

    def __init__(self, W: sp.csr_matrix):
        self.lo, self.hi = (1.0 / r for r in spectral_interval(W))

    def coordinates(self, a, v):
        """``(x, t)``, and the function that carries slopes in ``(a, v)`` to them."""
        up, down, root = a - self.lo, self.hi - a, np.sqrt(v)
        P, M = up**2 + v, down**2 + v
        y = (np.arctan2(root, up) + np.arctan2(root, down)) / 2.0
        x_a, x_v = (up / P + down / M) / 2.0, (1.0 / P - 1.0 / M) / 4.0
        flat = root < 1e-8
        ratio = np.where(flat, x_a, y / np.where(flat, 1.0, root))  # y / sqrt(v)
        t_a, t_v = y * root * (1.0 / M - 1.0 / P), ratio * x_a

        def carry(a_p, v_p):
            return x_a * a_p + x_v * v_p, t_a * a_p + t_v * v_p

        return np.log(P / M) / 4.0, y**2, carry

    def point(self, x: float, t: float) -> tuple[float, float]:
        """``(a, v)`` at ``(x, t)``."""
        ratio = np.exp(2.0 * (x + 1j * np.sqrt(t)))
        zeta = (self.lo + self.hi * ratio) / (1.0 + ratio)
        return zeta.real, zeta.imag**2


def _interpolant(x: np.ndarray, m: int, width: float):
    """``m`` Chebyshev nodes over the range of ``x``, widened upward to ``width``, and
    the weights that give a function's value and derivative at each ``x``."""
    from numpy.polynomial import chebyshev

    low = x.min()
    half = max(x.max() - low, width) / 2.0
    if not half:
        return np.array([low]), np.ones((x.size, 1)), np.zeros((x.size, 1))
    nodes, z = chebyshev.chebpts1(m), (x - low) / half - 1.0
    coef = np.linalg.inv(chebyshev.chebvander(nodes, m - 1))
    value = chebyshev.chebvander(z, m - 1) @ coef
    slope = chebyshev.chebval(z, chebyshev.chebder(coef)).T / half
    return low + half * (nodes + 1.0), value, slope


def _unit_mean_scores(d: _Design, par: _Parameters, logdet_gradient) -> np.ndarray:
    r"""The scores of :func:`_unit_mean_information` at each draw.

    They are the gradient of the log-likelihood

    .. math::
        \log|A| + \log|M| - \tfrac12\log|K| - \tfrac12(M\mathbf u)^\top K^{-1}M\mathbf u,

    in which :math:`K` depends, but for its scale, on two numbers (:func:`_mixture`).
    So :math:`\log|K|` and the products of the data's columns with :math:`K^{-1}` are
    interpolated over the draws' range of the two (:class:`_Plane`) and differentiated
    there, at one factorization a node.
    """
    W, rho, lam = d.W, par.rho, par.lam
    kappa = np.zeros_like(lam) if par.kappa is None else par.kappa
    total = par.sigma2 + par.tau
    U = np.column_stack([d.y, W @ d.y, d.X, d.WX])
    c = np.column_stack([np.ones(lam.size), -rho, -par.delta])  # u = U c
    # M u = [U, WU, W^2 U] (c, -(lam + kappa) c, lam kappa c)
    basis = np.hstack([U, W @ U, W @ (W @ U)])
    m1, m2 = -(lam + kappa)[:, None], (lam * kappa)[:, None]
    e = np.hstack([c, m1 * c, m2 * c])

    a, v, slopes = _mixture(lam, kappa, par.sigma2, par.tau)
    plane = _Plane(W)
    x, t, carry = plane.coordinates(a, v)
    # A tested parameter moves K even where the null fixes it, hence the widths.
    # log|K| and K^{-1} are singular at an imaginary part of pi / 2 and no nearer.
    reach = (np.pi / 2.0 - np.sqrt(t.max())) / (max(np.ptp(x), 0.05) / 2.0)
    m = 3 + int(18.0 / np.arcsinh(reach))
    x_nodes, x_value, x_slope = _interpolant(x, m, 0.05)
    t_nodes, t_value, t_slope = _interpolant(
        t, 5 + int(8.0 * t.max()), 0.02 if t.any() else 0.0
    )
    solver = _mixture_solver(W)
    products = np.zeros_like(e)  # e' basis' K^{-1} basis
    log_det, form = np.zeros((2, 2, lam.size))  # their slopes in x and t
    for i, x_i in enumerate(x_nodes):
        for j, t_j in enumerate(t_nodes):
            a_ij, v_ij = plane.point(x_i, t_j)
            solver.factorize([-a_ij, a_ij * a_ij + v_ij])
            e_K = e @ (basis.T @ solver.solve_factored(basis))
            products += (x_value[:, i] * t_value[:, j])[:, None] * e_K
            slope = np.stack(
                [x_slope[:, i] * t_value[:, j], x_value[:, i] * t_slope[:, j]]
            )
            log_det += slope * solver.logdet()
            form += slope * np.sum(e_K * e, axis=1)
    L0, L1, L2 = np.split(products / total[:, None], 3, axis=1)
    h = L0 + m1 * L1 + m2 * L2  # U' V^{-1} u
    in_x, in_t = log_det + form / total

    def through_K(slope):
        """The derivative of ``log|K| + (Mu)'K^{-1}Mu`` through ``(a, v)``."""
        k_x, k_t = carry(*slope)
        return k_x * in_x + k_t * in_t

    def of_filter(slope, own, other):
        """The score of the parameter ``own`` of one filter in ``M``, beside ``other``."""
        through_M = 2.0 * np.sum((other[:, None] * L2 - L1) * c, axis=1)
        return logdet_gradient(own) - (through_K(slope) + through_M) / 2.0

    in_lam, in_s2, in_tau, in_kappa = slopes
    scale = (d.N - np.sum(h * c, axis=1)) / total
    columns = [
        h[:, 2:],
        h[:, 1] + logdet_gradient(rho),
        of_filter(in_lam, lam, kappa),
        -(through_K(in_s2) + scale) / 2.0,
        -(through_K(in_tau) + scale) / 2.0,
    ]
    if par.kappa is not None:
        columns.append(of_filter(in_kappa, kappa, lam))
    return np.column_stack(columns)


def _estimation(parts, par: _Parameters, J: np.ndarray, free: np.ndarray):
    r"""What estimating :math:`\delta` takes from the scores' mean and information.

    ``parts`` are the independent samples of the null, each with whether its
    disturbances carry the random effects, ``J`` their information and ``free`` the
    coefficients the null estimates.  Returned for ``rho``, ``lam``, ``sigma2`` and,
    with random effects, ``tau`` and ``kappa``: :math:`\tfrac12\mathrm{tr}(V^{-1}V_j) -
    \tfrac12\mathrm{tr}(PV_j)`, and the same difference in the information, at the
    posterior mean.

    In the coordinates of :class:`_Covariance`, with :math:`Q = MZR` for the root
    :math:`RR^\top = (Z^\top V^{-1}Z)^{-1}`, they are :math:`\tfrac12\mathrm{tr}\,A_j`
    and :math:`\mathrm{tr}(Q^\top K^{-1}K_iK^{-1}K_jK^{-1}Q) -
    \tfrac12\mathrm{tr}(A_iA_j)`, with :math:`A_j = Q^\top K^{-1}K_jK^{-1}Q`.
    """
    root = _inverse_root(J[np.ix_(free, free)])
    q, k = J.shape[0] - par.delta.shape[1], root.shape[1]
    A, E = np.zeros((q, k, k)), np.zeros((q, q))
    for d, effects in parts:
        K = _Covariance(d, par, effects)
        KQ = K.solve(K.root((np.hstack([d.X, d.WX])[:, free] @ root).T))
        K_j = K.derivatives(KQ)
        solved = [K.solve(v) for v in K_j]
        m = len(K_j)  # without effects, theirs are zero
        A[:m] += [KQ @ v.T for v in K_j]
        E[:m, :m] += [[np.sum(u * v) for v in solved] for u in K_j]
    return np.trace(A, axis1=1, axis2=2) / 2.0, E - np.einsum("iab,jba->ij", A, A) / 2.0


def _wx_scale(d: _Design, delta) -> np.ndarray:
    """``sd(WX_k) / sd(WX beta)``, within periods under time effects."""
    k = d.X.shape[1] - (d.T - 1 if d.period_dummies else 0)
    own = np.column_stack([d.WX, d.lag(d.X[:, :k] @ delta[:k])])
    if d.period_dummies:
        own = own.reshape(d.T, d.N, -1)
        own = own - own.mean(axis=1, keepdims=True)
    sd = own.reshape(d.T * d.N, -1).std(axis=0)
    return sd[:-1] / sd[-1]


@dataclass
class GaussianScores:
    """Per-draw scores and posterior-mean information of one Gaussian null fit.

    The parameter order is ``delta`` (``k_x`` columns of ``X``, then ``k_wx``
    of ``WX``), ``rho``, ``lam``, ``sigma2``, and with random unit effects
    ``tau``, ``T`` times their variance, and ``kappa`` where they have a SAR;
    ``free`` indexes the ones the null estimates.  ``scores`` and ``info`` are the
    likelihood's; a test adds ``shift`` to the first and takes ``lost`` from the
    second, for the estimation of ``delta`` (:func:`_estimation`).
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
    ``theta``, ``unit_effect_sd`` that it has random unit effects, and
    ``unit_effect_lam`` that they have a SAR.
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
    others = [draws(name)[:, None] for name in d.lags]
    if d.period_dummies:
        others.append(_get_posterior_draws(idata, "time_effect"))
    k_b = k_x - sum(v.shape[1] for v in others)  # the columns beta multiplies
    wx = beta[:, k_b:] if d.durbin else np.zeros((D, k_wx))
    par = _Parameters(
        delta=with_mean(np.hstack([beta[:, :k_b], *others, wx])),
        rho=with_mean(draws("rho")),
        lam=with_mean(draws("lam")),
        sigma2=with_mean(draws("sigma") ** 2),
    )
    if d.random:
        par.tau = d.T * with_mean(draws("unit_effect_sd") ** 2)
        if "unit_effect_lam" in post:
            par.kappa = with_mean(draws("unit_effect_lam"))
        within, means = d.split()
        g, J_within = _sample_scores(within, par, model._logdet_gradient)
        at_mean, J = _unit_mean_information(means, par)
        at_draws = _unit_mean_scores(means, par.draws(), model._logdet_gradient)
        scores = np.vstack([at_draws, at_mean])
        m = J_within.shape[0]
        scores[:, :m] += g
        J[:m, :m] += J_within
        parts = [(within, False), (means, True)]
    else:
        scores, J = _sample_scores(d, par, model._logdet_gradient)
        parts = [(d, False)]

    p_z = k_x + k_wx
    fixed = set() if d.durbin else set(range(k_x, p_z))
    fixed |= (set() if has_rho else {p_z}) | (set() if has_lam else {p_z + 1})
    free = np.array([i for i in range(J.shape[0]) if i not in fixed])
    wx_scale = _wx_scale(d, par.delta[-1])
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
