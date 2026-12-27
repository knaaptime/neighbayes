r"""Bayesian LM diagnostic tests — flow variants.

The flow tests are the score tests of the flow model with lags of the outcome
and of the disturbance in three directions,

.. math::
    y = \sum_k \rho_k W_k y + X\beta + u, \qquad
    u = \sum_k \lambda_k W_k u + \varepsilon, \qquad
    \varepsilon \sim N(0, \sigma^2 I), \qquad k \in \{d, o, w\},

at a fitted :class:`~neighbayes.models.OLSFlow`, cross-section or panel, on the
construction of :mod:`._gaussian`: the score of the tested directions at every
posterior draw, Neyman-orthogonal to :math:`(\beta, \sigma^2)`, the efficient
information at the posterior mean, and the statistic at the posterior-mean
parameters.

A flow model often has a dummy per origin and per destination, so that
:math:`\beta` grows with the number of units, and a score that ignores the
estimation of :math:`\beta` is biased: :math:`(W_k\mathbf u)^\top\hat{\mathbf
u}/\sigma^2` has mean :math:`\mathrm{tr}(MW_k)`, not :math:`\mathrm{tr}\,W_k`,
with :math:`M` the projection off the columns of :math:`X`.  The tests take the
mean and variance the score has at the estimate of :math:`\beta`
(:cite:p:`mccullagh1990SimpleMethod`),

.. math::
    g_{\rho_k} &= (W_k y)^\top e/\sigma^2 - \mathrm{tr}(MW_k), \qquad
    g_{\lambda_k} = (W_k e)^\top e/\sigma^2 - \mathrm{tr}(MW_k), \\
    J_{\lambda_i\lambda_j} &= J_{\rho_i\lambda_j}
        = \mathrm{tr}(MW_i^\top MW_j + MW_iMW_j), \qquad
    J_{\rho_i\rho_j} = J_{\lambda_i\lambda_j}
        + (W_iX\beta)^\top W_jX\beta/\sigma^2,

which for :math:`\lambda` are the score and information of the restricted
likelihood.  With :math:`W_d = I \otimes W`, :math:`W_o = W \otimes I` and
:math:`W_w = W \otimes W` the traces of the :math:`W_k` factor,
:math:`\mathrm{tr}(A \otimes B) = \mathrm{tr}A\,\mathrm{tr}B`, and those of
:math:`I - M` come from the lags of a basis of :math:`X`, so nothing of the size
of the :math:`n^2` pairs squared is formed.

A robust test removes the directions it is robust to (Bera and Yoon 1993).  Only
:math:`W_kX\beta` tells a lag of the outcome from one of the disturbance, so the
lag test robust to error lags is defined when some :math:`W_kX\beta` lies
outside the columns of :math:`X`, and its degrees of freedom count the
directions that do.  A panel uses the Lee and Yu (2010) transformed likelihood
its demeaned data give: traces are counted by the Jacobian multiplier, and time
effects remove the direction :math:`\mathbf 1`, which every :math:`W_k` of a
row-standardized :math:`W` maps to itself.  The lag tests are those of the online
appendix of :cite:t:`knaap2026BayesianLagrangemultiplier`.

All public test functions return :class:`BayesianLMTestResult`.
"""

import weakref

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from neighbayes.diagnostics.lmtests._gaussian import efficient_lm
from neighbayes.diagnostics.lmtests.core import (
    BayesianLMTestResult,
    _finalize_lm,
    _get_posterior_draws,
)

#: The flow directions, in the order of the scores.
_DIRECTIONS = ("d", "o", "w")
#: Each direction's Kronecker factors, (origin, destination): I or W.
_FACTORS = {"d": ("I", "W"), "o": ("W", "I"), "w": ("W", "W")}

_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _flow_traces(W, time_fe: bool) -> tuple[np.ndarray, np.ndarray]:
    r"""Per-period ``tr(J W_k)`` and ``tr(J W_i' J W_j) + tr(J W_i J W_j)``.

    Without time effects :math:`J = I`; with them :math:`J` removes the mean
    across pairs, and :math:`\mathrm{tr}(JAJB) = \mathrm{tr}(AB) - (\mathbf
    1^\top AB\mathbf 1 + \mathbf 1^\top BA\mathbf 1)/N + (\mathbf 1^\top
    A\mathbf 1)(\mathbf 1^\top B\mathbf 1)/N^2`.
    """
    from neighbayes.graph import flow_lags

    W = sp.csr_matrix(W)
    n = W.shape[0]
    t1 = float(W.diagonal().sum())
    t2 = float(W.multiply(W.T).sum())
    t3 = float(W.multiply(W).sum())
    prod = {("I", "I"): n, ("I", "W"): t1, ("W", "I"): t1, ("W", "W"): t2}
    tprod = {("I", "I"): n, ("I", "W"): t1, ("W", "I"): t1, ("W", "W"): t3}
    single = {"I": n, "W": t1}
    tr = np.array(
        [single[_FACTORS[k][0]] * single[_FACTORS[k][1]] for k in _DIRECTIONS]
    )
    TS = np.empty((3, 3))
    TT = np.empty((3, 3))
    for i, a in enumerate(_DIRECTIONS):
        for j, b in enumerate(_DIRECTIONS):
            (ao, ad), (bo, bd) = _FACTORS[a], _FACTORS[b]
            TS[i, j] = prod[ao, bo] * prod[ad, bd]
            TT[i, j] = tprod[ao, bo] * tprod[ad, bd]
    if time_fe:
        N = n * n
        one = np.ones(N)
        r1 = np.column_stack(flow_lags(W, one))  # W_k 1
        c1 = np.column_stack(flow_lags(W.T.tocsr(), one))  # W_k' 1
        s = r1.sum(axis=0)
        tr = tr - s / N
        # tr(J W_i J W_j): a = W_i, b = W_j;  tr(J W_i' J W_j): a = W_i'.
        TS = TS - (c1.T @ r1 + r1.T @ c1) / N + np.outer(s, s) / N**2
        TT = TT - (r1.T @ r1 + c1.T @ c1) / N + np.outer(s, s) / N**2
    return tr, TT + TS


def _column_basis(X: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the columns of ``X``, which may be dependent.

    Demeaning leaves a zero column where the intercept was.
    """
    Q, R, _ = sla.qr(X, mode="economic", pivoting=True)
    size = np.abs(np.diag(R))
    return Q[:, size > size[0] * max(X.shape) * np.finfo(float).eps]


def _flow_scores(model):
    """Scores (a last row at the posterior mean), information and free indices.

    The parameters are the ``k`` coordinates of the mean on a basis of ``X``,
    then ``rho_d``, ``rho_o``, ``rho_w``, ``lam_d``, ``lam_o``, ``lam_w`` and
    ``sigma2``; the null estimates the first ``k`` and the last.
    """
    idata = model.inference_data
    cached = _CACHE.get(model)
    if cached is not None and cached[0] is idata:
        return cached[1]
    from neighbayes.graph import flow_lags

    post = idata.posterior
    spatial = [v for v in post if str(v).startswith(("rho", "lam"))]
    if spatial or "sigma" not in post:
        raise ValueError(
            "The flow LM tests take a Gaussian aspatial null (OLSFlow); "
            f"{type(model).__name__} "
            + (
                f"estimates {', '.join(map(str, spatial))}."
                if spatial
                else "is not Gaussian."
            )
        )
    y = np.asarray(model._y, dtype=np.float64)
    X = np.asarray(model._X, dtype=np.float64)
    W = sp.csr_matrix(model._W_sparse, dtype=np.float64)
    Wt = W.T.tocsr()
    T = int(getattr(model, "_T", 1))
    m = float(model._jacobian_T)
    # Time effects drop log(1 - rho) from the Jacobian only for a row-standardized
    # W, where tr(J W_k) = tr(W_k) - 1 accounts for it.
    time_fe = float(getattr(model, "_flow_jacobian_shift", 0.0)) != 0.0
    N = y.size // T

    def lag(v, W=W):
        out = np.stack(flow_lags(W, v, T=T))  # (3, ...) like v
        if time_fe:
            r = out.reshape(3, T, N, -1)
            out = (r - r.mean(axis=2, keepdims=True)).reshape(out.shape)
        return out

    beta = _get_posterior_draws(idata, "beta")
    if beta.shape[1] != X.shape[1]:
        raise NotImplementedError(
            f"The flow LM tests need beta over the design; {type(model).__name__}'s "
            f"posterior has {beta.shape[1]} coefficients for {X.shape[1]} columns."
        )
    sigma2 = _get_posterior_draws(idata, "sigma").reshape(-1) ** 2
    beta = np.vstack([beta, beta.mean(axis=0)])
    sigma2 = np.r_[sigma2, sigma2.mean()]
    s2 = sigma2[-1]

    # In the basis Q, y = resid + Q b_hat, and a draw's residual e is resid + Q h.
    Q = _column_basis(X)
    k = Q.shape[1]
    n_eff = float(model._n_effective) - k
    b_hat = Q.T @ y
    resid = y - Q @ b_hat
    b = beta @ (X.T @ Q)
    h = b_hat - b
    e = np.column_stack([np.ones(len(h)), h])
    U = np.column_stack([resid, Q])
    M = np.empty((3, k + 1, k + 1))  # U' W_k U
    M[:, :, 0] = lag(resid) @ U
    tr, T_blk = _flow_traces(W, time_fe)
    tr, T_blk = m * tr, m * T_blk
    width = max(1, 2**22 // y.size)
    for j in range(0, k, width):
        F, R = lag(Q[:, j : j + width]), lag(Q[:, j : j + width], Wt)
        M[:, :, j + 1 : j + 1 + width] = U.T @ F
        F, R = F.reshape(3, -1), R.reshape(3, -1)
        T_blk -= F @ F.T + R @ R.T + R @ F.T + F @ R.T
    A = M[:, 1:, 1:]
    tr = tr - np.trace(A, axis1=1, axis2=2)
    T_blk += np.einsum("iab,jab->ij", A, A) + np.einsum("iab,jba->ij", A, A)

    Wy_e = e @ (M @ np.r_[1.0, b_hat]).T
    We_e = np.einsum("da,kab,db->dk", e, M, e, optimize=True)
    ee = resid @ resid + np.sum(h * h, axis=1)
    g = np.column_stack(
        [
            h / sigma2[:, None],
            Wy_e / sigma2[:, None] - tr,
            We_e / sigma2[:, None] - tr,
            ee / (2.0 * sigma2**2) - n_eff / (2.0 * sigma2),
        ]
    )
    WXb = lag(Q @ b[-1])  # (3, n)
    rho, lam = slice(k, k + 3), slice(k + 3, k + 6)
    J = np.zeros((k + 7, k + 7))
    J[:k, :k] = np.eye(k) / s2
    J[:k, rho] = (A @ b[-1]).T / s2
    J[rho, rho] = T_blk + WXb @ WXb.T / s2
    J[rho, lam] = J[lam, lam] = T_blk
    J[rho, -1] = J[lam, -1] = tr / s2
    J[-1, -1] = n_eff / (2.0 * s2**2)
    J = np.triu(J) + np.triu(J, 1).T
    out = (g, J, [*range(k), k + 6], k)
    _CACHE[model] = (idata, out)
    return out


#: The lags of the outcome and of the disturbance, in the order of the scores.
_LAGS = ("rho_d", "rho_o", "rho_w")
_ERRORS = ("lam_d", "lam_o", "lam_w")


def _flow_test(
    model, tested, robust=(), *, test_type: str, details=None
) -> BayesianLMTestResult:
    g, J, free, k = _flow_scores(model)
    names = (*_LAGS, *_ERRORS)
    T = [k + names.index(d) for d in tested]
    R = [k + names.index(d) for d in robust]
    LM, statistic, df = efficient_lm(g, J, free, T, R, test_name=test_type)
    return _finalize_lm(
        LM, test_type=test_type, df=df, details=details, statistic=statistic
    )


def bayesian_lm_flow_destination_test(model) -> BayesianLMTestResult:
    r"""LM test for an omitted destination lag at an OLSFlow fit (H₀: ρ_d = 0).

    The score of :math:`\rho_d`, orthogonal to :math:`(\beta, \sigma^2)`
    (:cite:t:`lesage2008SpatialEconometric`; :cite:t:`dogan2021BayesianRobust`).

    Returns
    -------
    BayesianLMTestResult
        Per-draw LM samples, summary statistics and ``df = 1``.
    """
    return _flow_test(
        model, ("rho_d",), test_type="bayesian_lm_flow_destination",
        details={"direction": "d"},
    )  # fmt: skip


def bayesian_lm_flow_origin_test(model) -> BayesianLMTestResult:
    r"""LM test for an omitted origin lag at an OLSFlow fit (H₀: ρ_o = 0).

    See :func:`bayesian_lm_flow_destination_test`.
    """
    return _flow_test(
        model,
        ("rho_o",),
        test_type="bayesian_lm_flow_origin",
        details={"direction": "o"},
    )


def bayesian_lm_flow_od_test(model) -> BayesianLMTestResult:
    r"""LM test for an omitted network lag at an OLSFlow fit (H₀: ρ_w = 0).

    See :func:`bayesian_lm_flow_destination_test`.
    """
    return _flow_test(
        model, ("rho_w",), test_type="bayesian_lm_flow_od", details={"direction": "w"}
    )


def bayesian_lm_flow_joint_test(model) -> BayesianLMTestResult:
    r"""Joint LM test at an OLSFlow fit (H₀: ρ_d = ρ_o = ρ_w = 0).

    The three lag scores together, ``df = 3``.
    """
    return _flow_test(model, _LAGS, test_type="bayesian_lm_flow_joint")


def bayesian_lm_flow_separable_test(model) -> BayesianLMTestResult:
    r"""LM test toward the separable lag flow (H₀: ρ_d = ρ_o = 0).

    The separable model restricts :math:`\rho_w = -\rho_d\rho_o`, whose
    derivative at the null is zero, so its test is that of the destination and
    origin lags together, ``df = 2``.
    """
    return _flow_test(model, _LAGS[:2], test_type="bayesian_lm_flow_separable")


def bayesian_lm_flow_error_test(model) -> BayesianLMTestResult:
    r"""Joint LM test for omitted error lags at an OLSFlow fit.

    H₀: :math:`\lambda_d = \lambda_o = \lambda_w = 0`, toward
    :class:`~neighbayes.models.SEMFlow`, ``df = 3``.
    """
    return _flow_test(model, _ERRORS, test_type="bayesian_lm_flow_error")


def bayesian_robust_lm_flow_destination_test(model) -> BayesianLMTestResult:
    r"""Robust LM test for the destination lag at an OLSFlow fit.

    H₀: :math:`\rho_d = 0`, robust to local origin and network lags
    (:cite:t:`bera1993SpecificationTesting`, :cite:t:`anselin1996SimpleDiagnostic`,
    :cite:t:`dogan2021BayesianRobust`).
    """
    return _flow_test(
        model, ("rho_d",), ("rho_o", "rho_w"), test_type="bayesian_robust_lm_flow_destination",
        details={"direction": "d"},
    )  # fmt: skip


def bayesian_robust_lm_flow_origin_test(model) -> BayesianLMTestResult:
    r"""Robust LM test for the origin lag at an OLSFlow fit.

    H₀: :math:`\rho_o = 0`, robust to local destination and network lags; see
    :func:`bayesian_robust_lm_flow_destination_test`.
    """
    return _flow_test(
        model, ("rho_o",), ("rho_d", "rho_w"), test_type="bayesian_robust_lm_flow_origin",
        details={"direction": "o"},
    )  # fmt: skip


def bayesian_robust_lm_flow_od_test(model) -> BayesianLMTestResult:
    r"""Robust LM test for the network lag at an OLSFlow fit.

    H₀: :math:`\rho_w = 0`, robust to local destination and origin lags; see
    :func:`bayesian_robust_lm_flow_destination_test`.
    """
    return _flow_test(
        model, ("rho_w",), ("rho_d", "rho_o"), test_type="bayesian_robust_lm_flow_od",
        details={"direction": "w"},
    )  # fmt: skip


def bayesian_robust_lm_flow_joint_test(model) -> BayesianLMTestResult:
    r"""Joint LM test for the outcome's lags, robust to error lags.

    H₀: :math:`\rho_d = \rho_o = \rho_w = 0`, robust to local
    :math:`\lambda_d, \lambda_o, \lambda_w`
    (:cite:t:`bera1993SpecificationTesting`).  ``df`` is the number of
    directions in which :math:`W_kX\beta` leaves the columns of :math:`X`, at
    most 3; with none the test is undefined.
    """
    return _flow_test(model, _LAGS, _ERRORS, test_type="bayesian_robust_lm_flow_joint")


def bayesian_robust_lm_flow_error_test(model) -> BayesianLMTestResult:
    r"""Joint LM test for error lags, robust to lags of the outcome.

    H₀: :math:`\lambda_d = \lambda_o = \lambda_w = 0`, robust to local
    :math:`\rho_d, \rho_o, \rho_w`; see
    :func:`bayesian_robust_lm_flow_joint_test`.
    """
    return _flow_test(model, _ERRORS, _LAGS, test_type="bayesian_robust_lm_flow_error")
