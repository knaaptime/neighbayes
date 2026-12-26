"""Correctness of the unrestricted flow sampler's ρ-conditional target.

ρ's log-posterior given σ², β integrated out, and its gradient are checked against
finite differences and dense algebra under the exact log-determinant.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes._logdet._flow_aaa import FlowAAALogdet
from neighbayes.models import SARNegBinFlow
from neighbayes.samplers.flow import _gaussian as fr
from neighbayes.samplers.flow._gaussian import (
    SARFlowTarget,
    SEMFlowTarget,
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
    tgt = SARFlowTarget(W, y, X, logdet=_exact_value_and_grad(W))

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
        (SARFlowTarget, _directed_flow_data, False),
        (SEMFlowTarget, _directed_sem_data, True),
    ):
        W, y, X = data(n=n, seed=3)
        tgt = cls(W, y, X, logdet=_exact_value_and_grad(W))
        Ide = np.eye(n)
        K = (np.kron(Ide, W), np.kron(W, Ide), np.kron(W, W))

        def A_of(rho, K=K):
            return np.eye(n * n) - sum(r * k for r, k in zip(rho, K, strict=True))

        def X_of(A, X=X, sem=sem):
            return A @ X if sem else X

        sigma2 = 0.4
        rhos = (np.array([0.3, 0.2, -0.05]), np.array([-0.1, 0.4, 0.1]))
        got = [tgt.logpost_and_grad(r, sigma2)[0] for r in rhos]
        want = [_dense_marginal(tgt, A_of, X_of, r, sigma2) for r in rhos]
        np.testing.assert_allclose(got[0] - got[1], want[0] - want[1], rtol=1e-9)


def _filtered(W, rho, M, T=1):
    """``A(ρ) M``, period by period, from the Kronecker products."""
    I = np.eye(len(W))
    A = np.eye(len(W) ** 2) - sum(
        r * K
        for r, K in zip(rho, (np.kron(I, W), np.kron(W, I), np.kron(W, W)), strict=True)
    )
    return np.concatenate([A @ part for part in np.split(M, T)])


@pytest.mark.parametrize("cls", [SARFlowTarget, SEMFlowTarget])
@pytest.mark.parametrize("T, level", [(1, 0.0), (3, 0.0), (1, 1e6)])
def test_beta_and_sigma2_come_from_their_full_conditionals(cls, T, level):
    """The draws are those of a regression on every flow, and lose no digits to flows
    whose mean is far above their errors."""
    W, y, X = _directed_panel_sar_data(n=9, T=T, seed=5)
    y = y + level
    B = np.array([[0.5, 0.1], [0.1, 0.8]]) * max(1.0, level) ** 2
    prior = dict(beta_mu=np.array([2.0, -1.0]), beta_cov=B, sigma2_beta=1.7)
    tgt = cls(W, y, X, _exact_value_and_grad(W), T=T, n_eff=y.size - 4, **prior)
    rho, sigma2 = np.array([0.3, 0.2, -0.1]), 0.4
    got = tgt.draw_beta_sigma2(rho, np.random.default_rng(0), sigma2)

    rng = np.random.default_rng(0)
    e = _filtered(W, rho, y, T)
    Z = _filtered(W, rho, X, T) if cls is SEMFlowTarget else X
    P = Z.T @ Z / sigma2 + np.linalg.inv(B)
    mean = np.linalg.solve(P, Z.T @ e / sigma2 + np.linalg.solve(B, prior["beta_mu"]))
    beta = mean + np.linalg.solve(np.linalg.cholesky(P).T, rng.standard_normal(2))
    rate = 1.7 + 0.5 * np.sum((e - Z @ beta) ** 2)
    np.testing.assert_allclose(got[0], beta, rtol=1e-8)
    np.testing.assert_allclose(
        got[1], 1.0 / rng.gamma(2.0 + 0.5 * (y.size - 4), 1.0 / rate), rtol=1e-8
    )


@pytest.mark.parametrize("cls", [SARFlowTarget, SEMFlowTarget])
def test_a_design_with_no_columns(cls):
    """Fixed effects can absorb every covariate, which leaves ``ρ`` and ``σ²``."""
    W, y, X = _directed_flow_data(n=9, seed=5)
    logdet = _exact_value_and_grad(W)
    tgt = cls(W, y, X[:, :0], logdet)
    rho, sigma2 = np.array([0.3, 0.2, -0.1]), 0.4
    e = _filtered(W, rho, y)
    lags = [(y - _filtered(W, unit, y)) for unit in np.eye(3)]
    value, grad = tgt.logpost_and_grad(rho, sigma2)
    ld, ld_grad = logdet(*rho)
    np.testing.assert_allclose(value, ld - 0.5 * (e @ e) / sigma2, rtol=1e-10)
    np.testing.assert_allclose(grad, ld_grad + np.array(lags) @ e / sigma2, rtol=1e-9)
    beta, drawn = tgt.draw_beta_sigma2(rho, np.random.default_rng(0), sigma2)
    rate = tgt.sigma2_beta + 0.5 * (e @ e)
    want = 1.0 / np.random.default_rng(0).gamma(2.0 + 0.5 * y.size, 1.0 / rate)
    assert beta.size == 0
    np.testing.assert_allclose(drawn, want, rtol=1e-10)


def test_sample_gaussian_flow_returns_inferencedata():
    """The model-facing entry point returns InferenceData and recovers dominant ρ."""
    from neighbayes.samplers.flow._gaussian import sample_gaussian_flow

    W, y, X = _directed_flow_data(n=15, seed=7)
    idata = sample_gaussian_flow(
        "rho",
        W,
        y,
        X,
        draws=300,
        tune=300,
        chains=2,
        step_size=6e-4,
        coord_names=["const", "x1"],
        logdet=_exact_value_and_grad(W),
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


@pytest.mark.parametrize(
    "fixed_effects",
    [{}, dict(jacobian_T=2, n_eff=2 * 143, jacobian_shift=2.0)],
    ids=["none", "pair and time"],
)
def test_panel_rho_gradient_matches_finite_difference(fixed_effects):
    """The panel's ρ-gradient, with and without the fixed effects' Jacobian terms."""
    T = 3
    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=0)
    exact = _exact_value_and_grad(W)
    tgt = SARFlowTarget(W, y, X, exact, T=T, **fixed_effects)
    if fixed_effects:
        jacobian = 2 * exact(0.3, 0.2, 0.1)[0] - 2.0 * np.log(1.0 - 0.6)
        tgt.ld = exact(0.3, 0.2, 0.1)
        np.testing.assert_allclose(tgt.jacobian([0.3, 0.2, 0.1])[0], jacobian)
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
    from neighbayes.samplers.flow._gaussian import sample_gaussian_flow

    T = 3
    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=4)
    idata = sample_gaussian_flow(
        "rho",
        W,
        y,
        X,
        T=T,
        draws=300,
        tune=300,
        chains=2,
        step_size=5e-4,
        coord_names=["const", "x1"],
        logdet=_exact_value_and_grad(W),
        random_seed=1,
    )
    assert idata.posterior["rho_d"].shape == (2, 300)
    assert 0.15 < float(idata.posterior["rho_d"].mean()) < 0.45
    assert 0.05 < float(idata.posterior["rho_o"].mean()) < 0.35


def test_sem_rho_gradient_matches_finite_difference():
    """SEM target's λ-gradient equals a finite difference of its value (exact ld)."""
    W, y, X = _directed_sem_data(n=15, seed=0)
    tgt = SEMFlowTarget(W, y, X, logdet=_exact_value_and_grad(W))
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


def test_the_sem_flow_returns_inferencedata():
    """The SEM entry point returns InferenceData (lam_*) and recovers dominant λ."""
    from neighbayes.samplers.flow._gaussian import sample_gaussian_flow

    W, y, X = _directed_sem_data(n=15, seed=7)
    idata = sample_gaussian_flow(
        "lam",
        W,
        y,
        X,
        draws=300,
        tune=300,
        chains=2,
        step_size=6e-4,
        coord_names=["const", "x1"],
        logdet=_exact_value_and_grad(W),
        random_seed=1,
    )
    for v in ("lam_d", "lam_o", "lam_w", "sigma", "beta"):
        assert v in idata.posterior.data_vars
    assert idata.posterior["lam_d"].shape == (2, 300)
    assert 0.1 < float(idata.posterior["lam_d"].mean()) < 0.5


@pytest.mark.parametrize("prefix", ["rho", "lam"])
@pytest.mark.parametrize("T", [1, 3])
def test_the_log_likelihood_is_each_flows_density_with_the_jacobian(prefix, T):
    """Per draw: the residuals' Normal density plus ``T·log|A|`` spread over the flows."""
    import arviz as az

    from neighbayes.samplers.flow._gaussian import sample_gaussian_flow

    W, y, X = _directed_panel_sar_data(n=12, T=T, seed=4)
    logdet = _exact_value_and_grad(W)
    idata = sample_gaussian_flow(
        prefix, W, y, X, logdet, T=T, draws=60, tune=60, chains=2, random_seed=1
    )
    ll = idata.log_likelihood["obs"].values
    assert ll.shape == (2, 60, y.size)
    az.loo(idata)
    post = idata.posterior
    for chain, draw in ((0, 0), (1, 59)):
        at = dict(chain=chain, draw=draw)
        rho = [float(post[f"{prefix}_{k}"].isel(at)) for k in "dow"]
        beta, sigma = post["beta"].isel(at).values, float(post["sigma"].isel(at))
        jacobian = T * logdet(*rho)[0]
        Z = _filtered(W, rho, X, T) if prefix == "lam" else X
        z = (_filtered(W, rho, y, T) - Z @ beta) / sigma
        want = -0.5 * z**2 - np.log(sigma * np.sqrt(2 * np.pi)) + jacobian / y.size
        np.testing.assert_allclose(ll[chain, draw], want, atol=1e-9)
        np.testing.assert_allclose(
            float(idata.sample_stats["log_abs_det"].isel(at)), jacobian, atol=1e-9
        )


def test_compute_log_likelihood_false_omits_group_keeps_jacobian():
    """``compute_log_likelihood=False`` skips the pointwise group but still records
    the cheap per-draw Jacobian log|A| in sample_stats."""
    from neighbayes.samplers.flow._gaussian import sample_gaussian_flow

    W, y, X = _directed_flow_data(n=12, seed=1)
    idata = sample_gaussian_flow(
        "rho",
        W,
        y,
        X,
        draws=50,
        tune=50,
        chains=2,
        step_size=6e-4,
        logdet=_exact_value_and_grad(W),
        random_seed=1,
        compute_log_likelihood=False,
    )
    assert "log_likelihood" not in idata.children
    assert "log_abs_det" in idata.sample_stats.data_vars


def test_short_chain_with_exact_logdet_recovers_signs():
    """A short MALA-within-Gibbs run (exact ld) moves ρ toward the truth."""
    from neighbayes.samplers.flow._gaussian import run_flow_gibbs

    W, y, X = _directed_flow_data(n=15, seed=3)
    tgt = SARFlowTarget(W, y, X, logdet=_exact_value_and_grad(W))
    post = run_flow_gibbs(tgt, draws=400, tune=400, step_size=6e-4, seed=1)
    # True ρ = (0.3, 0.2, -0.05): dominant components positive, small and finite.
    assert np.isfinite(post["rho"]).all()
    rho_d, rho_o, _ = post["rho"].mean(axis=0)
    assert 0.0 < rho_d < 0.9
    assert rho_o > 0.0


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
    tgt = SARFlowTarget(W, y, X, logdet=ld, bounds=bounds)
    kw = {"draws": 50, "tune": 400, **kw}
    return fr.run_flow_gibbs(tgt, seed=10 + chain, **kw)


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
    ld = FlowAAALogdet(W)
    kept = [
        bool(_rho_chain(W, y, X, ld, c, bounds=bounds)["rho_independence"])
        for c in range(2)
    ]
    assert kept == [keeps, keeps]


def test_the_kept_laplace_t_samples_the_same_posterior_as_mala(monkeypatch):
    """Kept-t chains and MALA-only chains agree within Monte Carlo error."""
    import arviz as az

    W, y, X = _rook_flow_data(7, (0.3, 0.25, -0.1), seed=3)
    ld = FlowAAALogdet(W)

    def run():
        out = [_rho_chain(W, y, X, ld, c, draws=2000) for c in range(2)]
        d = np.array([o["rho"] for o in out])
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
    out = _rho_chain(W, y, X, FlowAAALogdet(W), 0, tune=2 * fr._LAPLACE_T_TRIAL)
    assert not out["rho_independence"]


# -- the prior's bounds -------------------------------------------------------


def test_the_prior_is_its_box_where_the_filter_is_stable():
    """Not ``Σ|ρ| < 1``, which leaves out half the stable region or more."""
    W, y, X = _rook_flow_data(4, (0.3, 0.25, -0.1), seed=3)
    tgt = SARFlowTarget(W, y, X, FlowAAALogdet(W), bounds=(-0.5, 0.65))
    assert tgt.in_bounds([0.6, 0.5, -0.35])
    assert not tgt.in_bounds([0.6, 0.5, 0.0])  # unstable
    assert not tgt.in_bounds([0.7, 0.0, 0.0])  # past the upper bound
    assert not tgt.in_bounds([0.5, 0.5, -0.55])  # past the lower one


@pytest.mark.parametrize("bounds", [(0.4, 0.9), (0.0, -0.2)])
def test_bounds_with_no_stable_filter_raise(bounds):
    W, y, X = _rook_flow_data(4, (0.3, 0.25, -0.1), seed=3)
    with pytest.raises(ValueError, match="stable nowhere"):
        _rho_chain(W, y, X, FlowAAALogdet(W), 0, bounds=bounds)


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
    draws, logq = zip(*(steps.draw(mean, scale, rng) for _ in range(4000)), strict=True)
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
    ld = FlowAAALogdet(W)
    runs = [
        _rho_chain(W, y, X, ld, c, bounds=bounds, tune=600, draws=2500)
        for c in range(2)
    ]
    d = np.array([o["rho"] for o in runs])
    ess = np.array([float(az.ess(d[..., k])) for k in range(3)])
    assert ess.min() > 500
    assert bounds[0] <= d.min() and d.max() <= bounds[1]

    # The posterior over (ρ, σ²) by Gauss-Legendre, β integrated out in closed form.
    tgt = SARFlowTarget(W, y, X, logdet=ld, bounds=bounds)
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
