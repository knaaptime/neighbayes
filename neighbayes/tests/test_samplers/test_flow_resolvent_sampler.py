"""Correctness of the resolvent-gradient flow sampler's ρ-conditional target.

The novel coupling is the ρ log-posterior given σ², β integrated out, and its
gradient (exact data term + resolvent log-determinant).  We validate the gradient against a finite difference of
the target value using the *exact* log-determinant — deterministic and fast, with no
GMRES or MCMC loop.  (End-to-end posterior recovery is a GPU benchmark.)
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes._logdet._flow_kron_traces import FlowKronTraceLogdet
from neighbayes.models import SARNegBinFlow
from neighbayes.samplers.flow import _gaussian as fr
from neighbayes.samplers.flow._gaussian import (
    FlowResolventTarget,
    SEMFlowResolventTarget,
)
from neighbayes.tests.helpers import flow_form, flow_logdet_grad_exact

sar_negbin_separable = flow_form(SARNegBinFlow, separable=True)


def _directed_sem_data(n, seed):
    """SEM flow: y = Xβ + u, A(λ) u = ε."""
    rng = np.random.default_rng(seed)
    A = (rng.uniform(size=(n, n)) < 0.2).astype(float)
    np.fill_diagonal(A, 0.0)
    A[A.sum(1) == 0, 0] = 1.0
    W = A / A.sum(1, keepdims=True)
    N = n * n
    Ide = np.eye(n)
    WF = 0.3 * np.kron(Ide, W) + 0.2 * np.kron(W, Ide) - 0.05 * np.kron(W, W)
    X = np.column_stack([np.ones(N), rng.standard_normal(N)])
    beta = np.array([1.0, -0.5])
    u = np.linalg.solve(np.eye(N) - WF, 0.4 * rng.standard_normal(N))
    y = X @ beta + u
    return W, y, X


def _directed_flow_data(n, seed):
    rng = np.random.default_rng(seed)
    A = (rng.uniform(size=(n, n)) < 0.2).astype(float)
    np.fill_diagonal(A, 0.0)
    A[A.sum(1) == 0, 0] = 1.0
    W = A / A.sum(1, keepdims=True)
    N = n * n
    Ide = np.eye(n)
    WF = 0.3 * np.kron(Ide, W) + 0.2 * np.kron(W, Ide) - 0.05 * np.kron(W, W)
    X = np.column_stack([np.ones(N), rng.standard_normal(N)])
    beta = np.array([1.0, -0.5])
    y = np.linalg.solve(np.eye(N) - WF, X @ beta + 0.4 * rng.standard_normal(N))
    return W, y, X


def _exact_value_and_grad(W):
    lam = np.linalg.eigvals(W)
    li, lj = lam[:, None], lam[None, :]

    def _vg(rd, ro, rw):
        mu = ro * li + rd * lj + rw * (li * lj)
        val = float(np.sum(np.log(np.abs(1.0 - mu))))
        return val, flow_logdet_grad_exact(W, rd, ro, rw)

    return _vg


def test_rho_gradient_matches_finite_difference():
    """logpost_and_grad's gradient equals a finite difference of its value (exact ld)."""
    W, y, X = _directed_flow_data(n=15, seed=0)
    tgt = FlowResolventTarget(W, y, X, logdet_value_and_grad=_exact_value_and_grad(W))

    sigma2 = 0.3
    h = 1e-6
    for rho in ([0.3, 0.2, -0.05], [0.5, 0.1, 0.1], [-0.2, 0.4, -0.1]):
        rho = np.array(rho)
        _, grad = tgt.logpost_and_grad(rho, sigma2)
        fd = np.zeros(3)
        for k in range(3):
            rp, rm = rho.copy(), rho.copy()
            rp[k] += h
            rm[k] -= h
            vp, _ = tgt.logpost_and_grad(rp, sigma2)
            vm, _ = tgt.logpost_and_grad(rm, sigma2)
            fd[k] = (vp - vm) / (2 * h)
        np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-3)


def _dense_marginal(tgt, A_of, X_of, rho, sigma2):
    """``J log|A| + log N(Ay; AX b0, σ² I + AX B0 X'A')``, β integrated densely
    under the target's own prior covariance ``B0`` (the default's is full)."""
    A = A_of(rho)
    Xt = X_of(A)
    B0 = np.linalg.inv(tgt.prior_prec)
    S = sigma2 * np.eye(A.shape[0]) + Xt @ B0 @ Xt.T
    r = A @ tgt.y - Xt @ tgt.beta_mu
    _, logdet_S = np.linalg.slogdet(S)
    _, logdet_A = np.linalg.slogdet(A)
    return logdet_A - 0.5 * logdet_S - 0.5 * r @ np.linalg.solve(S, r)


def test_collapsed_target_is_the_beta_marginal():
    """β integrated out of ρ's conditional matches the dense Gaussian marginal (SAR, SEM)."""
    n = 6
    for cls, data, sem in (
        (FlowResolventTarget, _directed_flow_data, False),
        (SEMFlowResolventTarget, _directed_sem_data, True),
    ):
        W, y, X = data(n=n, seed=3)
        tgt = cls(W, y, X, logdet_value_and_grad=_exact_value_and_grad(W))
        Ide = np.eye(n)
        K = (np.kron(Ide, W), np.kron(W, Ide), np.kron(W, W))

        def A_of(rho):
            return np.eye(n * n) - sum(r * k for r, k in zip(rho, K))

        def X_of(A, sem=sem):
            return A @ X if sem else X

        sigma2 = 0.4
        rhos = (np.array([0.3, 0.2, -0.05]), np.array([-0.1, 0.4, 0.1]))
        got = [tgt.logpost_and_grad(r, sigma2)[0] for r in rhos]
        want = [_dense_marginal(tgt, A_of, X_of, r, sigma2) for r in rhos]
        np.testing.assert_allclose(got[0] - got[1], want[0] - want[1], rtol=1e-9)


def test_Ay_is_linear_in_rho():
    """A(ρ)y = y - Lρ uses the precomputed lags and is exactly linear in ρ."""
    W, y, X = _directed_flow_data(n=12, seed=1)
    tgt = FlowResolventTarget(W, y, X, logdet_value_and_grad=_exact_value_and_grad(W))
    r1 = tgt.Ay(np.array([0.3, 0.2, -0.05]))
    r2 = tgt.Ay(np.array([0.1, 0.0, 0.2]))
    mid = tgt.Ay(np.array([0.2, 0.1, 0.075]))
    np.testing.assert_allclose(mid, 0.5 * (r1 + r2), atol=1e-12)


def test_sample_flow_resolvent_returns_inferencedata():
    """The model-facing entry point returns InferenceData and recovers dominant ρ."""
    from neighbayes.samplers.flow._gaussian import sample_flow_resolvent

    W, y, X = _directed_flow_data(n=15, seed=7)
    idata = sample_flow_resolvent(
        W,
        y,
        X,
        draws=300,
        tune=300,
        chains=2,
        step_size=6e-4,
        coord_names=["const", "x1"],
        logdet_value_and_grad=_exact_value_and_grad(W),
        random_seed=1,
    )
    for v in ("rho_d", "rho_o", "rho_w", "sigma", "beta"):
        assert v in idata.posterior.data_vars
    assert idata.posterior["rho_d"].shape == (2, 300)
    assert idata.posterior["beta"].shape == (2, 300, 2)
    # Dominant components recover (true ρ_d=0.3, ρ_o=0.2).
    assert 0.15 < float(idata.posterior["rho_d"].mean()) < 0.45
    assert 0.05 < float(idata.posterior["rho_o"].mean()) < 0.35
    # Which ρ kernel each chain kept after its warmup trial.
    assert len(idata.attrs["rho_independence"]) == 2


def _directed_panel_sar_data(n, T, seed):
    """Panel SAR flow: for each period t, A y_t = X_t β + ε_t (stacked period-major)."""
    rng = np.random.default_rng(seed)
    A = (rng.uniform(size=(n, n)) < 0.2).astype(float)
    np.fill_diagonal(A, 0.0)
    A[A.sum(1) == 0, 0] = 1.0
    W = A / A.sum(1, keepdims=True)
    Nf = n * n
    Ide = np.eye(n)
    WF = 0.3 * np.kron(Ide, W) + 0.2 * np.kron(W, Ide) - 0.05 * np.kron(W, W)
    Ainv = np.linalg.inv(np.eye(Nf) - WF)
    beta = np.array([1.0, -0.5])
    ys, Xs = [], []
    for _ in range(T):
        Xt = np.column_stack([np.ones(Nf), rng.standard_normal(Nf)])
        yt = Ainv @ (Xt @ beta + 0.4 * rng.standard_normal(Nf))
        ys.append(yt)
        Xs.append(Xt)
    return W, np.concatenate(ys), np.vstack(Xs)


def test_panel_rho_gradient_matches_finite_difference():
    """Panel (T>1) ρ-gradient matches a finite difference; log-det scaled by T."""
    T = 3
    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=0)
    tgt = FlowResolventTarget(
        W, y, X, T=T, logdet_value_and_grad=_exact_value_and_grad(W)
    )
    assert tgt.T == T and tgt.Ntot == y.shape[0]
    sigma2 = 0.3
    h = 1e-6
    for rho in ([0.3, 0.2, -0.05], [0.5, 0.1, 0.1]):
        rho = np.array(rho)
        _, grad = tgt.logpost_and_grad(rho, sigma2)
        fd = np.zeros(3)
        for k in range(3):
            rp, rm = rho.copy(), rho.copy()
            rp[k] += h
            rm[k] -= h
            vp, _ = tgt.logpost_and_grad(rp, sigma2)
            vm, _ = tgt.logpost_and_grad(rm, sigma2)
            fd[k] = (vp - vm) / (2 * h)
        np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-3)


def test_panel_sample_recovers_dominant_rho():
    """A short panel run (T>1, exact ld) recovers the dominant ρ components."""
    from neighbayes.samplers.flow._gaussian import sample_flow_resolvent

    T = 3
    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=4)
    idata = sample_flow_resolvent(
        W,
        y,
        X,
        T=T,
        draws=300,
        tune=300,
        chains=2,
        step_size=5e-4,
        coord_names=["const", "x1"],
        logdet_value_and_grad=_exact_value_and_grad(W),
        random_seed=1,
    )
    assert idata.posterior["rho_d"].shape == (2, 300)
    assert 0.15 < float(idata.posterior["rho_d"].mean()) < 0.45
    assert 0.05 < float(idata.posterior["rho_o"].mean()) < 0.35


def test_sem_rho_gradient_matches_finite_difference():
    """SEM target's λ-gradient equals a finite difference of its value (exact ld)."""
    W, y, X = _directed_sem_data(n=15, seed=0)
    tgt = SEMFlowResolventTarget(
        W, y, X, logdet_value_and_grad=_exact_value_and_grad(W)
    )
    sigma2 = 0.3
    h = 1e-6
    for rho in ([0.3, 0.2, -0.05], [0.5, 0.1, 0.1], [-0.2, 0.4, -0.1]):
        rho = np.array(rho)
        _, grad = tgt.logpost_and_grad(rho, sigma2)
        fd = np.zeros(3)
        for k in range(3):
            rp, rm = rho.copy(), rho.copy()
            rp[k] += h
            rm[k] -= h
            vp, _ = tgt.logpost_and_grad(rp, sigma2)
            vm, _ = tgt.logpost_and_grad(rm, sigma2)
            fd[k] = (vp - vm) / (2 * h)
        np.testing.assert_allclose(grad, fd, rtol=1e-4, atol=1e-3)


def test_sample_sem_flow_resolvent_returns_inferencedata():
    """The SEM entry point returns InferenceData (lam_*) and recovers dominant λ."""
    from neighbayes.samplers.flow._gaussian import sample_sem_flow_resolvent

    W, y, X = _directed_sem_data(n=15, seed=7)
    idata = sample_sem_flow_resolvent(
        W,
        y,
        X,
        draws=300,
        tune=300,
        chains=2,
        step_size=6e-4,
        coord_names=["const", "x1"],
        logdet_value_and_grad=_exact_value_and_grad(W),
        random_seed=1,
    )
    for v in ("lam_d", "lam_o", "lam_w", "sigma", "beta"):
        assert v in idata.posterior.data_vars
    assert idata.posterior["lam_d"].shape == (2, 300)
    assert 0.1 < float(idata.posterior["lam_d"].mean()) < 0.5


def test_inferencedata_carries_jacobian_and_loglik():
    """The resolvent InferenceData attaches per-draw log|A| and a pointwise
    log_likelihood whose per-draw sum equals Gaussian density + T·log|A|."""
    import arviz as az

    from neighbayes.samplers.flow._gaussian import (
        FlowResolventTarget,
        sample_flow_resolvent,
    )

    W, y, X = _directed_flow_data(n=15, seed=7)
    vg = _exact_value_and_grad(W)
    idata = sample_flow_resolvent(
        W,
        y,
        X,
        draws=200,
        tune=200,
        chains=2,
        step_size=6e-4,
        coord_names=["const", "x1"],
        logdet_value_and_grad=vg,
        random_seed=1,
    )
    assert "log_likelihood" in idata.children and "sample_stats" in idata.children
    assert idata.sample_stats["log_abs_det"].shape == (2, 200)
    assert idata.log_likelihood["obs"].shape == (2, 200, 15 * 15)
    # az.loo consumes the pointwise log-likelihood without error.
    az.loo(idata)

    # The Jacobian is genuinely inside the pointwise ll: Σ_obs ll == gaussian + log|A|.
    tgt = FlowResolventTarget(W, y, X, logdet_value_and_grad=vg)
    post = idata.posterior
    rho = np.array(
        [
            float(post["rho_d"][0, 0]),
            float(post["rho_o"][0, 0]),
            float(post["rho_w"][0, 0]),
        ]
    )
    beta = post["beta"][0, 0].values
    s2 = float(post["sigma"][0, 0]) ** 2
    r = tgt.residual(rho, beta)
    gauss = float(
        (-0.5 * np.log(2 * np.pi) - 0.5 * np.log(s2) - 0.5 * (r * r) / s2).sum()
    )
    ld_val, _ = vg(rho[0], rho[1], rho[2])
    ll_sum = float(idata.log_likelihood["obs"][0, 0].sum())
    np.testing.assert_allclose(ll_sum, gauss + ld_val, atol=1e-6)
    np.testing.assert_allclose(
        float(idata.sample_stats["log_abs_det"][0, 0]), ld_val, atol=1e-8
    )


def test_panel_jacobian_scales_with_T_in_loglik():
    """For the panel (T>1) the joint per-draw ll includes T·log|A|, and the stored
    log_abs_det equals T·log|A|."""
    from neighbayes.samplers.flow._gaussian import (
        FlowResolventTarget,
        sample_flow_resolvent,
    )

    T = 3
    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=4)
    vg = _exact_value_and_grad(W)
    idata = sample_flow_resolvent(
        W,
        y,
        X,
        T=T,
        draws=150,
        tune=150,
        chains=2,
        step_size=5e-4,
        coord_names=["const", "x1"],
        logdet_value_and_grad=vg,
        random_seed=1,
    )
    assert idata.log_likelihood["obs"].shape == (2, 150, T * 12 * 12)
    tgt = FlowResolventTarget(W, y, X, T=T, logdet_value_and_grad=vg)
    post = idata.posterior
    rho = np.array(
        [
            float(post["rho_d"][0, 0]),
            float(post["rho_o"][0, 0]),
            float(post["rho_w"][0, 0]),
        ]
    )
    beta = post["beta"][0, 0].values
    s2 = float(post["sigma"][0, 0]) ** 2
    r = tgt.residual(rho, beta)
    gauss = float(
        (-0.5 * np.log(2 * np.pi) - 0.5 * np.log(s2) - 0.5 * (r * r) / s2).sum()
    )
    ld_val, _ = vg(rho[0], rho[1], rho[2])
    ll_sum = float(idata.log_likelihood["obs"][0, 0].sum())
    np.testing.assert_allclose(ll_sum, gauss + T * ld_val, atol=1e-6)
    np.testing.assert_allclose(
        float(idata.sample_stats["log_abs_det"][0, 0]), T * ld_val, atol=1e-8
    )


def test_compute_log_likelihood_false_omits_group_keeps_jacobian():
    """``compute_log_likelihood=False`` skips the pointwise group but still records
    the cheap per-draw Jacobian log|A| in sample_stats."""
    from neighbayes.samplers.flow._gaussian import sample_flow_resolvent

    W, y, X = _directed_flow_data(n=12, seed=1)
    idata = sample_flow_resolvent(
        W,
        y,
        X,
        draws=50,
        tune=50,
        chains=2,
        step_size=6e-4,
        logdet_value_and_grad=_exact_value_and_grad(W),
        random_seed=1,
        compute_log_likelihood=False,
    )
    assert "log_likelihood" not in idata.children
    assert "log_abs_det" in idata.sample_stats.data_vars


def test_attach_flow_log_abs_det_is_diagnostic_not_loglik():
    """The count-model helper writes per-draw log|A| to sample_stats and does NOT
    create/alter a log_likelihood group (the discrete count LOO must stay clean).
    At small n the exact eigenvalue path is used, so the value matches the reference
    exactly and scales exactly with T."""
    import arviz as az

    from neighbayes.samplers.flow._gaussian import attach_flow_log_abs_det

    W, y, X = _directed_flow_data(n=14, seed=2)  # n << exact_max_n → exact path
    nchain, ndraw = 2, 4
    rd, ro, rw = 0.3, 0.2, -0.05
    idata = az.from_dict(
        {
            "posterior": {
                "rho_d": rd * np.ones((nchain, ndraw)),
                "rho_o": ro * np.ones((nchain, ndraw)),
                "rho_w": rw * np.ones((nchain, ndraw)),
                "beta": np.random.default_rng(0).standard_normal((nchain, ndraw, 2)),
            }
        },
        coords={"coefficient": ["const", "x1"]},
        dims={"beta": ["coefficient"]},
    )
    attach_flow_log_abs_det(idata, W, T=1)
    assert "sample_stats" in idata.children
    assert "log_likelihood" not in idata.children  # never pollutes the count LOO
    lad1 = idata.sample_stats["log_abs_det"].values
    assert lad1.shape == (nchain, ndraw)

    lam = np.linalg.eigvals(W)
    li, lj = lam[:, None], lam[None, :]
    exact = float(np.sum(np.log(np.abs(1.0 - (ro * li + rd * lj + rw * (li * lj))))))
    np.testing.assert_allclose(lad1, exact, atol=1e-9)  # exact path is exact

    # T only rescales the (same) log|A| — an exact ×3.
    attach_flow_log_abs_det(idata, W, T=3)
    np.testing.assert_allclose(
        idata.sample_stats["log_abs_det"].values, 3.0 * exact, atol=1e-9
    )


def test_attach_flow_log_abs_det_skips_aspatial_posterior():
    """A posterior without the spatial-filter parameters (aspatial NegBinFlow) is
    skipped gracefully rather than raising."""
    import arviz as az

    from neighbayes.samplers.flow._gaussian import attach_flow_log_abs_det

    W, y, X = _directed_flow_data(n=10, seed=0)
    idata = az.from_dict(
        {"posterior": {"alpha": np.ones((2, 3)), "beta": np.zeros((2, 3, 2))}},
        coords={"coefficient": ["const", "x1"]},
        dims={"beta": ["coefficient"]},
    )
    attach_flow_log_abs_det(idata, W, T=1)  # must not raise
    assert "log_abs_det" not in (
        idata.sample_stats.data_vars if "sample_stats" in idata.children else {}
    )


def test_separable_count_flow_log_abs_det_uses_closed_form(monkeypatch):
    """Separable count flow classes take log|A| from n f(rho_d) + n f(rho_o),
    never from the resolvent route, which factors the N x N system (KLU ran out
    of memory at N = 9.68M).  The value equals the exact double sum with
    rho_w = -rho_d rho_o, and T rescales it."""
    import arviz as az

    import neighbayes.samplers.flow._gaussian as fr

    W, _, X = _directed_flow_data(n=12, seed=4)
    y = np.random.default_rng(4).poisson(3.0, size=X.shape[0])
    model = SARNegBinFlow(y, X, W, separable=True, logdet_method="eigenvalue")

    def _no_resolvent(*args, **kwargs):
        raise AssertionError("separable class reached the resolvent route")

    monkeypatch.setattr(fr, "attach_flow_log_abs_det", _no_resolvent)

    nchain, ndraw = 2, 3
    rd = np.array([[0.3, 0.1, -0.2], [0.25, 0.0, 0.4]])
    ro = np.array([[0.2, -0.3, 0.15], [0.05, 0.35, -0.1]])
    idata = az.from_dict({"posterior": {"rho_d": rd, "rho_o": ro, "rho_w": -rd * ro}})
    model._attach_flow_log_abs_det(idata)
    lad = idata.sample_stats["log_abs_det"].values
    assert lad.shape == (nchain, ndraw)
    assert "log_likelihood" not in idata.children

    lam = np.linalg.eigvals(W)
    li, lj = lam[:, None], lam[None, :]
    exact = np.array(
        [
            np.sum(np.log(np.abs(1.0 - (b * li + a * lj - a * b * (li * lj)))))
            for a, b in zip(rd.ravel(), ro.ravel())
        ]
    ).reshape(nchain, ndraw)
    np.testing.assert_allclose(lad, exact, rtol=1e-8, atol=1e-8)

    model._T = 3
    model._attach_flow_log_abs_det(idata)
    np.testing.assert_allclose(
        idata.sample_stats["log_abs_det"].values, 3.0 * exact, rtol=1e-8, atol=1e-8
    )


def test_short_chain_with_exact_logdet_recovers_signs():
    """A short MALA-within-Gibbs run (exact ld, no GMRES) moves ρ toward the truth."""
    from neighbayes.samplers.flow._gaussian import run_flow_resolvent_gibbs

    W, y, X = _directed_flow_data(n=15, seed=3)
    tgt = FlowResolventTarget(W, y, X, logdet_value_and_grad=_exact_value_and_grad(W))
    post = run_flow_resolvent_gibbs(tgt, draws=400, tune=400, step_size=6e-4, seed=1)
    # True ρ = (0.3, 0.2, -0.05): dominant components positive, small and finite.
    assert np.isfinite(post["rho_d"]).all()
    assert post["rho_d"].mean() > 0.0
    assert post["rho_o"].mean() > 0.0
    assert abs(post["rho_d"].mean()) < 0.9


# -- the Laplace t independence step behind its warmup trial ------------------


def _rook_flow_data(side, rho, seed):
    """An undirected (rook) unrestricted flow with ``rho = (ρ_d, ρ_o, ρ_w)``."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    from neighbayes.dgp.utils import rook_grid_weights

    rng = np.random.default_rng(seed)
    W, _ = rook_grid_weights(side)
    W = sp.csr_matrix(W)
    n = W.shape[0]
    eye = sp.identity(n, format="csr")
    A = (
        sp.identity(n * n, format="csr")
        - rho[0] * sp.kron(eye, W)
        - rho[1] * sp.kron(W, eye)
        - rho[2] * sp.kron(W, W)
    )
    X = np.column_stack([np.ones(n * n), rng.standard_normal(n * n)])
    y = spsolve(A.tocsc(), X @ np.array([1.0, -0.5]) + rng.standard_normal(n * n))
    return W, y, X


def _rho_chain(W, y, X, ld, chain, bounds=(-1.0, 1.0), **kw):
    tgt = FlowResolventTarget(
        W, y, X, logdet_value_and_grad=ld, seed=chain, bounds=bounds
    )
    kw = {"draws": 50, "tune": 400, **kw}
    return fr.run_flow_resolvent_gibbs(
        tgt, seed=10 + chain, compute_log_likelihood=False, progressbar=False, **kw
    )


@pytest.mark.parametrize(
    "rho, bounds, keeps",
    [
        # Near-Gaussian posteriors, the second with Σ|ρ| above 1.
        ((0.3, 0.25, -0.1), (-1.0, 1.0), True),
        ((0.55, 0.42, 0.0), (-1.0, 1.0), True),
        # Σρ ≈ 0.99 a posteriori, cut by the edge of the stable region.
        ((0.55, 0.45, -0.003), (-1.0, 1.0), False),
        # The Laplace is centered past a bound.
        ((0.3, 0.25, -0.1), (0.0, 1.0), False),
    ],
)
def test_the_trial_keeps_the_laplace_t_only_where_it_fits(rho, bounds, keeps):
    W, y, X = _rook_flow_data(7, rho, seed=3)
    ld = FlowKronTraceLogdet(W)
    kept = [
        bool(_rho_chain(W, y, X, ld, c, bounds=bounds)["rho_independence"])
        for c in range(2)
    ]
    assert kept == [keeps, keeps]


def test_the_kept_laplace_t_samples_the_same_posterior_as_mala(monkeypatch):
    """Kept-t chains and MALA-only chains agree within Monte Carlo error."""
    import arviz as az

    W, y, X = _rook_flow_data(7, (0.3, 0.25, -0.1), seed=3)
    ld = FlowKronTraceLogdet(W)

    def run():
        out = [_rho_chain(W, y, X, ld, c, draws=2000) for c in range(2)]
        d = np.array(
            [np.column_stack([o["rho_d"], o["rho_o"], o["rho_w"]]) for o in out]
        )
        ess = np.array([float(az.ess(d[..., k])) for k in range(3)])
        flat = d.reshape(-1, 3)
        return (
            [bool(o["rho_independence"]) for o in out],
            flat.mean(0),
            flat.var(0) / ess,
        )

    kept, mean_t, mcse2_t = run()
    assert kept == [True, True]
    monkeypatch.setattr(fr, "_LAPLACE_T_TRIAL", 10**9)  # no room for a trial
    kept, mean_m, mcse2_m = run()
    assert kept == [False, False]
    assert np.all(np.abs(mean_t - mean_m) < 4.0 * np.sqrt(mcse2_t + mcse2_m))


def test_a_warmup_too_short_for_the_trial_keeps_mala(monkeypatch):
    def no_trial(*args, **kwargs):
        raise AssertionError("the Laplace t was built without room for its trial")

    monkeypatch.setattr(fr, "_LaplaceT", no_trial)
    W, y, X = _rook_flow_data(5, (0.3, 0.25, -0.1), seed=3)
    out = _rho_chain(W, y, X, FlowKronTraceLogdet(W), 0, tune=2 * fr._LAPLACE_T_TRIAL)
    assert not out["rho_independence"]


# -- the prior's bounds -------------------------------------------------------


def test_the_prior_is_its_box_where_the_filter_is_stable():
    """Not ``Σ|ρ| < 1``, which leaves out half the stable region or more."""
    W, y, X = _rook_flow_data(4, (0.3, 0.25, -0.1), seed=3)
    tgt = FlowResolventTarget(W, y, X, bounds=(-0.5, 0.65))
    assert tgt.in_bounds([0.6, 0.5, -0.35])
    assert not tgt.in_bounds([0.6, 0.5, 0.0])  # unstable
    assert not tgt.in_bounds([0.7, 0.0, 0.0])  # past the upper bound
    assert not tgt.in_bounds([0.5, 0.5, -0.55])  # past the lower one


@pytest.mark.parametrize("bounds", [(0.4, 0.9), (0.0, -0.2)])
def test_bounds_with_no_stable_filter_raise(bounds):
    W, y, X = _rook_flow_data(4, (0.3, 0.25, -0.1), seed=3)
    with pytest.raises(ValueError, match="stable nowhere"):
        _rho_chain(W, y, X, FlowKronTraceLogdet(W), 0, bounds=bounds)


METRIC = np.array([[1.0, 0.3, -0.5], [0.3, 0.8, -0.4], [-0.5, -0.4, 1.5]])


@pytest.mark.parametrize(
    "mean",
    [(0.1, 0.2, 0.0), (0.9, 0.2, -1.1), (6.0, -4.0, 0.0)],
    ids=["inside", "past two bounds", "far past them"],
)
def test_the_cut_proposal_has_the_density_it_reports(mean):
    """It integrates to 1 over the box, and its draws have its moments."""
    box, scale, mean = (-0.4, 0.6), 0.5, np.array(mean)
    steps = fr._BoxNormal(METRIC, box, mean)
    x, w = np.polynomial.legendre.leggauss(24)
    x, w = 0.1 + 0.5 * x, 0.5 * w
    points = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel()
    unscaled = (2.0 * np.pi) ** 1.5 * scale**3 * np.sqrt(np.linalg.det(METRIC))
    p = weights * np.exp([steps.logq(r, mean, scale) for r in points]) / unscaled
    np.testing.assert_allclose(p.sum(), 1.0, rtol=1e-6)

    rng = np.random.default_rng(0)
    draws, logq = zip(*(steps.draw(mean, scale, rng) for _ in range(4000)))
    draws = np.array(draws)
    assert box[0] <= draws.min() and draws.max() <= box[1]
    np.testing.assert_allclose(logq[0], steps.logq(draws[0], mean, scale))
    exact = p @ points
    sd = np.sqrt(p @ (points - exact) ** 2)
    assert np.all(np.abs(draws.mean(axis=0) - exact) < 4.0 * sd / np.sqrt(4000))
    np.testing.assert_allclose(draws.std(axis=0), sd, rtol=0.06)


@pytest.mark.parametrize(
    "rho, bounds",
    [
        # ρ_w held at 0, the default prior's bound; ρ_d and ρ_o at the upper one.
        ((0.5, 0.4, -0.2), (0.0, 1.0)),
        ((0.45, 0.4, 0.0), (-1.0, 0.3)),
    ],
)
def test_a_chain_held_at_a_bound_samples_the_exact_posterior(rho, bounds):
    """Its steps used to land past the bound and be rejected: R-hat reached 7.8."""
    import arviz as az

    W, y, X = _rook_flow_data(5, rho, seed=3)
    ld = FlowKronTraceLogdet(W)
    runs = [
        _rho_chain(W, y, X, ld, c, bounds=bounds, tune=600, draws=2500)
        for c in range(2)
    ]
    d = np.array([np.column_stack([o["rho_d"], o["rho_o"], o["rho_w"]]) for o in runs])
    ess = np.array([float(az.ess(d[..., k])) for k in range(3)])
    assert ess.min() > 500
    assert bounds[0] <= d.min() and d.max() <= bounds[1]

    # The posterior over (ρ, σ²) by Gauss-Legendre, β integrated out in closed form.
    tgt = FlowResolventTarget(W, y, X, logdet_value_and_grad=ld, bounds=bounds)
    draws, sigma2 = d.reshape(-1, 3), np.concatenate([o["sigma"] for o in runs]) ** 2
    pad = 0.1 * np.ptp(draws, axis=0)
    lo = np.maximum(draws.min(axis=0) - pad, bounds[0])
    hi = np.minimum(draws.max(axis=0) + pad, bounds[1])
    x, w = np.polynomial.legendre.leggauss(12)
    s2 = np.interp(x, (-1, 1), (0.95 * sigma2.min(), 1.05 * sigma2.max()))
    logp, points, weights = [], [], []
    for i in np.ndindex(12, 12, 12):
        r = lo + (hi - lo) * (x[list(i)] + 1.0) / 2.0
        if not tgt.in_bounds(r):
            continue
        tgt.unbounded_logpost_and_grad(r, 1.0)
        for j, v in enumerate(s2):
            rest = 0.5 * (y.size - X.shape[1]) + tgt.sigma2_alpha + 1.0
            value = tgt.logpost_cached(r, v)[0]
            logp.append(value - rest * np.log(v) - tgt.sigma2_beta / v)
            points.append(r)
            weights.append(w[list(i)].prod() * w[j])
    p = np.exp(np.array(logp) - max(logp)) * weights
    p /= p.sum()
    mean = p @ np.array(points)
    sd = np.sqrt(p @ (np.array(points) - mean) ** 2)
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 4.0 * sd / np.sqrt(ess))
    np.testing.assert_allclose(draws.std(axis=0), sd, rtol=0.12)
