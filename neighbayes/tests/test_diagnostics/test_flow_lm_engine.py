"""The flow LM tests (:mod:`neighbayes.diagnostics.lmtests.flow`).

The scores must be the gradient of the flow model's log-likelihood at its
aspatial null, cross-section and Lee-Yu panels alike, less its mean at the
estimated coefficients, and the information their covariance there; and the tests
must hold their size with a dummy per origin and per destination.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes.diagnostics.lmtests import (
    bayesian_lm_flow_joint_test,
    bayesian_robust_lm_flow_joint_test,
)
from neighbayes.diagnostics.lmtests.flow import _flow_scores

n, T = 5, 3
N = n * n


def _weights():
    rng = np.random.default_rng(0)
    adj = rng.random((n, n)) < 0.4
    adj = adj | adj.T
    np.fill_diagonal(adj, False)
    for i in range(n):
        if not adj[i].any():
            adj[i, (i + 1) % n] = adj[(i + 1) % n, i] = True
    return adj / adj.sum(1, keepdims=True)


WN = _weights()
W = sp.csr_matrix(WN)
WK = [np.kron(np.eye(n), WN), np.kron(WN, np.eye(n)), np.kron(WN, WN)]


class _Model:
    """A flow fit as the tests read it (weak-referenceable, unlike a namespace)."""

    def __init__(self, y, X, design, beta, s2, extra=None):
        periods, m, shift, n_eff = _dims(design)
        self._y, self._X, self._W_sparse = y, X, W
        self._jacobian_T, self._n_effective = m, n_eff
        if design is not None:
            self._T, self._flow_jacobian_shift = periods, shift
        post = {"beta": beta[None, None, :], "sigma": np.array([[np.sqrt(s2)]])}
        post.update(extra or {})
        self.inference_data = az.from_dict({"posterior": post})


def _dims(design):
    """Periods, Jacobian multiplier, time-effects shift and effective n."""
    if design is None:
        return 1, 1.0, 0.0, N
    unit, time = design in (1, 3), design in (2, 3)
    m = T - 1 if unit else T
    return T, m, (m if time else 0.0), (N - time) * (T - unit)


def _demean(v, design):
    v = v.reshape(T, N, -1).copy()
    if design in (1, 3):
        v = v - v.mean(axis=0, keepdims=True)
    if design in (2, 3):
        v = v - v.mean(axis=1, keepdims=True)
    return v.reshape(T * N, -1).squeeze()


def _data(design, rng, intercept=3.0):
    periods = _dims(design)[0]
    X = np.c_[np.ones(periods * N), rng.standard_normal((periods * N, 2))]
    beta = np.array([intercept, 0.8, -0.4])
    if design:
        X, beta = _demean(X, design), np.r_[0.0, beta[1:]]
    return X, beta


def _loglik(y, X, beta, rho, lam, s2, design):
    """The flow log-likelihood, Lee-Yu transformed for a panel."""
    periods, m, shift, n_eff = _dims(design)
    A, B = (
        np.eye(N) - sum(r * w for r, w in zip(par, WK, strict=True))
        for par in (rho, lam)
    )
    e = y.copy()
    for F, mean in ((A, X @ beta), (B, 0.0)):
        e = (e.reshape(periods, N) @ F.T).ravel()
        if shift:
            e = _demean(e, 2)
        e = e - mean
    jac = sum(m * np.linalg.slogdet(F)[1] for F in (A, B))
    jac -= shift * (np.log(1 - sum(rho)) + np.log(1 - sum(lam)))
    return jac - 0.5 * n_eff * np.log(2 * np.pi * s2) - e @ e / (2 * s2)


def _fit(y, X):
    return np.linalg.pinv(X) @ y


DESIGNS = [None, 0, 1, 2, 3]
IDS = ["cross-section", "pooled", "unit FE", "time FE", "two-way FE"]


@pytest.mark.parametrize("design", DESIGNS, ids=IDS)
def test_scores_are_the_loglikelihood_gradient(design):
    rng = np.random.default_rng(1)
    X, beta = _data(design, rng)
    y = X @ beta + X[:, 1] ** 2 + rng.standard_normal(X.shape[0])
    if design:
        y = _demean(y, design)
    s2 = 1.3
    g, J, free, k = _flow_scores(_Model(y, X, design, beta, s2))
    p = beta.size
    theta = np.r_[beta, np.zeros(6), s2]

    def f(t):
        return _loglik(y, X, t[:p], t[p : p + 3], t[p + 3 : p + 6], t[-1], design)

    h = 1e-6
    fd = np.array([(f(theta + e) - f(theta - e)) / (2 * h) for e in np.eye(p + 7) * h])
    P = X @ np.linalg.pinv(X)
    I_T = np.eye(_dims(design)[0])
    mean = np.array([np.sum(P * np.kron(I_T, w).T) for w in WK])  # tr(P W_k)
    np.testing.assert_allclose(g[-1, k:-1], fd[p:-1] + np.r_[mean, mean], atol=1e-6)
    np.testing.assert_allclose(g[-1, -1], fd[-1] + k / (2 * s2), atol=1e-6)
    # The mean's coordinates are on a basis of X.
    np.testing.assert_allclose(np.sum(g[-1, :k] ** 2), fd[:p] @ _gram_inv(X) @ fd[:p])


def _gram_inv(X):
    return np.linalg.pinv(X.T @ X, rcond=1e-10)


def test_a_spatial_or_count_flow_is_refused():
    rng = np.random.default_rng(2)
    X, beta = _data(None, rng)
    y = X @ beta + rng.standard_normal(N)
    sar = _Model(y, X, None, beta, 1.0, {"rho_d": np.array([[0.2]])})
    with pytest.raises(ValueError, match="estimates rho_d"):
        bayesian_lm_flow_joint_test(sar)
    nb = _Model(y, X, None, beta, 1.0)
    nb.inference_data = az.from_dict(
        {"posterior": {"beta": beta[None, None, :], "alpha": np.array([[2.0]])}}
    )
    with pytest.raises(ValueError, match="not Gaussian"):
        bayesian_lm_flow_joint_test(nb)


def test_without_a_pair_covariate_the_lags_and_errors_are_not_told_apart():
    """The robust tests count the directions in which ``W_k X beta`` leaves ``X``."""
    rng = np.random.default_rng(4)
    dest, orig = (
        np.tile(rng.standard_normal(n), n),
        np.repeat(rng.standard_normal(n), n),
    )
    X = np.c_[np.ones(N), dest, orig]
    y = X @ [1.0, 0.5, 0.5] + rng.standard_normal(N)
    # W_w X beta is the sum of the other two, up to the intercept.
    assert (
        bayesian_robust_lm_flow_joint_test(_Model(y, X, None, _fit(y, X), 1.0)).df == 2
    )
    D = np.c_[np.kron(np.eye(n), np.ones((n, 1))), np.kron(np.ones((n, 1)), np.eye(n))]
    with pytest.warns(RuntimeWarning, match="cannot tell"):
        result = bayesian_robust_lm_flow_joint_test(_Model(y, D, None, _fit(y, D), 1.0))
    assert np.isnan(result.bayes_pvalue)


@pytest.mark.validation
@pytest.mark.parametrize("design", [None, 1, 2, 3], ids=IDS[:1] + IDS[2:])
def test_information_is_the_covariance_of_the_scores_at_the_estimate(design):
    rng = np.random.default_rng(3)
    X, beta = _data(design, rng)
    s2 = 0.7
    G, info = [], 0.0
    R = 5000
    for _ in range(R):
        y = X @ beta + np.sqrt(s2) * rng.standard_normal(X.shape[0])
        if design:
            y = _demean(y, design)
        g, J, _, k = _flow_scores(_Model(y, X, design, _fit(y, X), s2))
        G.append(g[-1, k:])
        # Net of the estimated mean, whose own score is zero here.
        info = info + (J[k:, k:] - J[k:, :k] @ J[:k, k:] * s2) / R
    G = np.array(G)
    C = np.cov(G.T)
    se = np.sqrt((np.outer(np.diag(C), np.diag(C)) + C**2) / R)
    assert np.abs(G.mean(0) / np.sqrt(np.diag(C) / R)).max() < 4.5
    assert (np.abs(C - info) / se).max() < 4.5


@pytest.mark.validation
@pytest.mark.parametrize("dummies", [False, True], ids=["attributes", "dummies"])
@pytest.mark.parametrize("periods", [1, 3])
def test_suites_hold_their_size_at_their_null(dummies, periods):
    """Rejections at 5% over 600 datasets, at the flat prior's posterior mean."""
    from libpysal.graph import Graph
    from libpysal.weights import lat2W

    from neighbayes.models.flow import OLSFlow

    side = 6
    units = side**2
    G = Graph.from_W(lat2W(side, side)).transform("r")
    rng = np.random.default_rng(6)
    x = [rng.standard_normal((units**2 * periods, 1)), np.ones((units**2 * periods, 1))]
    if dummies:
        one, eye = np.ones((units, 1)), np.eye(units)
        D = np.c_[np.kron(eye, one)[:, 1:], np.kron(one, eye)[:, 1:]]
        x.append(np.tile(D, (periods, 1)))
    else:
        x.append(rng.standard_normal((len(x[0]), 2)))
    X = np.hstack(x)
    beta = np.r_[1.0, rng.standard_normal(X.shape[1] - 1)]
    pinv = np.linalg.pinv(X)
    panel = {} if periods == 1 else {"T": periods}
    rejections = []
    for _ in range(600):
        y = X @ beta + rng.standard_normal(len(X))
        model = OLSFlow(y, X, G, **panel)
        b = pinv @ y
        e = y - X @ b
        s2 = e @ e / (len(y) - X.shape[1] - 2)
        post = {"beta": b[None, None], "sigma": np.array([[np.sqrt(s2)]])}
        model._idata = az.from_dict({"posterior": post})
        rejections.append(model.spatial_diagnostics()["p_value"] < 0.05)
    rate = np.mean(rejections, axis=0)
    # Five standard errors of a 5% test over 600 datasets.
    assert np.all(rate < 0.095), dict(zip(rejections[0].index, rate, strict=True))
