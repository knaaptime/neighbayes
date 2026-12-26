"""Tests for Negative Binomial flow and panel-flow model variants."""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.models import (
    NegBinFlow,
    SARHurdleNegBinFlow,
    SARNegBinFlow,
    SARZINBFlow,
)
from neighbayes.tests.helpers import flow_form

negbin_flow = flow_form(NegBinFlow)
sar_negbin_flow = flow_form(SARNegBinFlow)
sar_negbin_separable = flow_form(SARNegBinFlow, separable=True)
sar_zinb_flow = flow_form(SARZINBFlow, separable=True)


def _small_negbin_flow(seed: int = 0):
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(n=6, seed=seed)


def _small_panel_negbin_flow(seed: int = 0):
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(n=5, T=3, seed=seed)


class TestNegativeBinomialFlowConstruction:
    def test_negbin_sar_flow_builds(self):
        data = _small_negbin_flow(seed=1)
        model = SARNegBinFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        pm_model = model._build_pymc_model()
        assert "alpha" in pm_model.named_vars

    def test_negbin_flow_builds(self):
        data = _small_negbin_flow(seed=3)
        model = NegBinFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        pm_model = model._build_pymc_model()
        assert "alpha" in pm_model.named_vars


class TestNegativeBinomialPanelFlowConstruction:
    def test_negbin_panel_separable_builds(self):
        data = _small_panel_negbin_flow(seed=5)
        model = SARNegBinFlow(
            separable=True,
            y=data["y"],
            W=data["G"],
            X=data["X"],
            T=3,
            col_names=data["col_names"],
        )
        pm_model = model._build_pymc_model()
        assert "alpha" in pm_model.named_vars

    def test_negbin_panel_aspatial_builds(self):
        data = _small_panel_negbin_flow(seed=6)
        model = NegBinFlow(
            y=data["y"],
            W=data["G"],
            X=data["X"],
            T=3,
            col_names=data["col_names"],
        )
        pm_model = model._build_pymc_model()
        assert "alpha" in pm_model.named_vars

    def test_negbin_panel_pair_effects_build(self):
        """The aspatial flow's pair effects are random effects (see
        test_count_panel_fe.py), not demeaning; the SAR flow's are fixed only."""
        data = _small_panel_negbin_flow(seed=7)
        kw = dict(
            y=data["y"], W=data["G"], X=data["X"], T=3, col_names=data["col_names"]
        )
        model = NegBinFlow(pair_effects="random", time_effects=True, **kw)
        assert list(model._feature_names) == list(data["col_names"])
        pm_model = model._build_pymc_model()
        assert {"alpha", "pair_effect", "pair_effect_sd", "time_effect"} <= set(
            pm_model.named_vars
        )
        with pytest.raises(NotImplementedError, match="no random pair effects"):
            SARNegBinFlow(pair_effects="random", **kw)


def _check_beta_recovery(
    idata, beta_d_true, beta_o_true, gamma_dist_true, k=2, tol=0.4
):
    """Assert beta coefficient recovery for flow models.

    Design matrix layout (flow_design_matrix, k_d=k_o=k):
      [0] intercept      → DGP true = 0
      [1] intra indicator→ DGP true = 0
      [2:2+k] beta_d     → checked here
      [2+k:2+2k] beta_o  → checked here
      [-1] log_dist (gamma_dist) → checked here
    """

    beta_hat = idata.posterior["beta"].mean(dim=["chain", "draw"]).values
    beta_d_hat = beta_hat[2 : 2 + k]
    beta_o_hat = beta_hat[2 + k : 2 + 2 * k]
    gamma_dist_hat = float(beta_hat[-1])

    for i, (true_val, hat_val) in enumerate(zip(beta_d_true, beta_d_hat, strict=True)):
        assert abs(hat_val - true_val) < tol, (
            f"beta_d[{i}] recovery failed: true={true_val:.3f}, hat={hat_val:.3f}"
        )
    for i, (true_val, hat_val) in enumerate(zip(beta_o_true, beta_o_hat, strict=True)):
        assert abs(hat_val - true_val) < tol, (
            f"beta_o[{i}] recovery failed: true={true_val:.3f}, hat={hat_val:.3f}"
        )
    assert abs(gamma_dist_hat - gamma_dist_true) < tol, (
        f"gamma_dist recovery failed: true={gamma_dist_true:.3f}, hat={gamma_dist_hat:.3f}"
    )


@pytest.mark.slow
class TestNegativeBinomialFlowRecovery:
    """Parameter recovery checks for NB flow variants (deselected by default)."""

    def test_negbin_sar_flow_recovers_all_params(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        rho_d_true, rho_o_true, rho_w_true = 0.25, 0.2, 0.1
        beta_d_true, beta_o_true = [1.5, -0.8], [0.7, 1.2]
        gamma_dist_true = -0.5
        alpha_true = 2.0

        out = simulate_sar_negbin_flow(
            n=15,
            rho_d=rho_d_true,
            rho_o=rho_o_true,
            rho_w=rho_w_true,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=42,
        )
        model = SARNegBinFlow(
            out["y_vec"],
            out["X"],
            out["G"],
            col_names=out["col_names"],
        )
        idata = model.fit(
            sampler="gibbs",
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=42,
            progressbar=False,
        )

        rho_d_hat = float(idata.posterior["rho_d"].mean())
        rho_o_hat = float(idata.posterior["rho_o"].mean())
        rho_w_hat = float(idata.posterior["rho_w"].mean())
        alpha_hat = float(idata.posterior["alpha"].mean())

        assert abs(rho_d_hat - rho_d_true) < 0.20, (
            f"rho_d: {rho_d_hat:.3f} vs {rho_d_true}"
        )
        assert abs(rho_o_hat - rho_o_true) < 0.20, (
            f"rho_o: {rho_o_hat:.3f} vs {rho_o_true}"
        )
        assert abs(rho_w_hat - rho_w_true) < 0.20, (
            f"rho_w: {rho_w_hat:.3f} vs {rho_w_true}"
        )
        assert abs(alpha_hat - alpha_true) < 1.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )

        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true)

    def test_negbin_sar_flow_separable_recovers_all_params(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        rho_d_true, rho_o_true = 0.4, 0.3
        beta_d_true, beta_o_true = [1.2, -0.6], [0.9, 1.1]
        gamma_dist_true = -0.5
        alpha_true = 1.8

        out = simulate_sar_negbin_flow(
            n=15,
            rho_d=rho_d_true,
            rho_o=rho_o_true,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=43,
            separable=True,
        )
        model = SARNegBinFlow(
            out["y_vec"],
            out["X"],
            out["G"],
            separable=True,
            col_names=out["col_names"],
        )
        idata = model.fit(
            sampler="gibbs",
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=43,
            progressbar=False,
        )

        rho_d_hat = float(idata.posterior["rho_d"].mean())
        rho_o_hat = float(idata.posterior["rho_o"].mean())
        alpha_hat = float(idata.posterior["alpha"].mean())

        # Separable NB recovery exhibits materially higher Monte-Carlo variability
        # than the unrestricted NB flow recovery case on this small synthetic sample.
        assert abs(rho_d_hat - rho_d_true) < 0.45, (
            f"rho_d: {rho_d_hat:.3f} vs {rho_d_true}"
        )
        assert abs(rho_o_hat - rho_o_true) < 0.30, (
            f"rho_o: {rho_o_hat:.3f} vs {rho_o_true}"
        )
        assert abs(alpha_hat - alpha_true) < 1.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )

        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true, tol=0.8)


@pytest.mark.slow
class TestNegativeBinomialPanelFlowRecovery:
    """Parameter recovery checks for panel NB flow variants."""

    def test_negbin_panel_sar_recovers_all_params(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        rho_d_true, rho_o_true, rho_w_true = 0.25, 0.2, 0.1
        beta_d_true, beta_o_true = [1.4, -0.7], [0.8, 1.1]
        gamma_dist_true = -0.5
        alpha_true = 2.2

        out = simulate_sar_negbin_flow(
            n=7,
            T=5,
            rho_d=rho_d_true,
            rho_o=rho_o_true,
            rho_w=rho_w_true,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=44,
        )
        model = SARNegBinFlow(
            y=out["y"],
            W=out["G"],
            X=out["X"],
            T=5,
            col_names=out["col_names"],
        )
        idata = model.fit(
            sampler="gibbs",
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=44,
            progressbar=False,
        )

        rho_d_hat = float(idata.posterior["rho_d"].mean())
        rho_o_hat = float(idata.posterior["rho_o"].mean())
        rho_w_hat = float(idata.posterior["rho_w"].mean())
        alpha_hat = float(idata.posterior["alpha"].mean())

        assert abs(rho_d_hat - rho_d_true) < 0.25, (
            f"rho_d: {rho_d_hat:.3f} vs {rho_d_true}"
        )
        assert abs(rho_o_hat - rho_o_true) < 0.25, (
            f"rho_o: {rho_o_hat:.3f} vs {rho_o_true}"
        )
        assert abs(rho_w_hat - rho_w_true) < 0.25, (
            f"rho_w: {rho_w_hat:.3f} vs {rho_w_true}"
        )
        # alpha is weakly identified on this sample (52% zeros, heavy tail):
        # the exact-likelihood MLE on this realization is ~4.0, so the full
        # posterior mean legitimately sits well above the DGP value of 2.2.
        assert abs(alpha_hat - alpha_true) < 3.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )

        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true)

    def test_negbin_panel_sar_separable_recovers_all_params(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        rho_d_true, rho_o_true = 0.4, 0.3
        beta_d_true, beta_o_true = [1.3, -0.5], [0.6, 1.0]
        gamma_dist_true = -0.5
        alpha_true = 1.7

        # n=10/T=6 (NT=600): at NT≈250 this realization has a competing joint
        # mode (rho_o≈0 with beta_d absorbing the origin-side signal) that
        # beats the DGP truth in exact likelihood — the (rho_o, beta) split is
        # simply not identified there.
        out = simulate_sar_negbin_flow(
            n=10,
            T=6,
            rho_d=rho_d_true,
            rho_o=rho_o_true,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=45,
            separable=True,
        )
        model = SARNegBinFlow(
            separable=True,
            y=out["y"],
            W=out["G"],
            X=out["X"],
            T=6,
            col_names=out["col_names"],
        )
        idata = model.fit(
            sampler="gibbs",
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=45,
            progressbar=False,
        )

        rho_d_hat = float(idata.posterior["rho_d"].mean())
        rho_o_hat = float(idata.posterior["rho_o"].mean())
        alpha_hat = float(idata.posterior["alpha"].mean())

        assert abs(rho_d_hat - rho_d_true) < 0.35, (
            f"rho_d: {rho_d_hat:.3f} vs {rho_d_true}"
        )
        assert abs(rho_o_hat - rho_o_true) < 0.30, (
            f"rho_o: {rho_o_hat:.3f} vs {rho_o_true}"
        )
        assert abs(alpha_hat - alpha_true) < 1.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )

        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true, tol=0.8)


@pytest.mark.slow
class TestNegBinFlowAspatialRecovery:
    """Recovery for the aspatial NegBinFlow (no spatial parameters)."""

    def test_negbin_flow_recovers_beta_and_alpha(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        beta_d_true, beta_o_true = [1.5, -0.8], [0.7, 1.2]
        gamma_dist_true = -0.5
        alpha_true = 2.0

        out = simulate_sar_negbin_flow(
            n=15,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=42,
        )
        model = NegBinFlow(
            out["y_vec"],
            out["X"],
            out["G"],
            col_names=out["col_names"],
        )
        idata = model.fit(
            sampler="gibbs",
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=42,
            progressbar=False,
        )

        alpha_hat = float(idata.posterior["alpha"].mean())
        assert abs(alpha_hat - alpha_true) < 1.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )
        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true)


@pytest.mark.slow
class TestNegBinFlowPanelAspatialRecovery:
    """Recovery for the aspatial negbin_flow (no spatial parameters)."""

    def test_negbin_flow_panel_recovers_beta_and_alpha(self):
        from neighbayes.dgp import simulate_sar_negbin_flow

        beta_d_true, beta_o_true = [1.4, -0.7], [0.8, 1.1]
        gamma_dist_true = -0.5
        alpha_true = 2.2

        out = simulate_sar_negbin_flow(
            n=7,
            T=5,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=beta_d_true,
            beta_o=beta_o_true,
            gamma_dist=gamma_dist_true,
            alpha=alpha_true,
            seed=42,
        )
        model = NegBinFlow(
            y=out["y"],
            W=out["G"],
            X=out["X"],
            T=5,
            col_names=out["col_names"],
        )
        idata = model.fit(
            draws=1500,
            tune=1500,
            chains=2,
            random_seed=42,
            progressbar=False,
        )

        alpha_hat = float(idata.posterior["alpha"].mean())
        assert abs(alpha_hat - alpha_true) < 3.5, (
            f"alpha: {alpha_hat:.3f} vs {alpha_true}"
        )
        _check_beta_recovery(idata, beta_d_true, beta_o_true, gamma_dist_true)


class TestFlowGibbsBackend:
    """Flow models default to the Gibbs ``backend="auto"``, resolved per configuration."""

    def test_public_fits_default_to_auto(self):
        import inspect

        from neighbayes._backends import select_backend

        for cls in (SARNegBinFlow, NegBinFlow, SARZINBFlow, SARHurdleNegBinFlow):
            default = inspect.signature(cls.fit).parameters["backend"].default
            assert default is None, cls.__name__
        assert select_backend("gibbs", None, {}) == "auto"

    def test_auto_takes_jax_only_where_a_kernel_exists(self):
        pytest.importorskip("jax")
        data = _small_negbin_flow(seed=3)
        model = SARNegBinFlow(data["y_vec"], data["X"], data["G"])
        assert model._resolve_gibbs_backend("auto", jax=True) == "jax"
        assert model._resolve_gibbs_backend("auto", jax=False) == "numpy"
        assert model._resolve_gibbs_backend("numpy", jax=True) == "numpy"

    def test_explicit_jax_without_a_kernel_raises(self):
        """The aspatial flow used to ignore ``"jax"`` and run NumPy."""
        data = _small_negbin_flow(seed=4)
        model = NegBinFlow(data["y_vec"], data["X"], data["G"])
        with pytest.raises(ValueError, match="not supported"):
            model.fit(draws=5, tune=5, chains=1, progressbar=False, backend="jax")

    def test_unrestricted_panel_auto_runs_numpy(self):
        """The unrestricted JAX kernel is cross-section only, so a panel stays NumPy."""
        data = _small_panel_negbin_flow(seed=5)
        model = SARNegBinFlow(
            data["y"], data["X"], data["G"], T=3, col_names=data["col_names"]
        )
        assert (
            model._resolve_gibbs_backend(
                "auto", jax=not model._count_effects and model._T == 1
            )
            == "numpy"
        )
        with pytest.raises(ValueError, match="not supported"):
            model.fit(draws=5, tune=5, chains=1, progressbar=False, backend="jax")


@pytest.mark.parametrize("separable", [False, True])
@pytest.mark.parametrize("T", [1, 3])
def test_recorded_log_abs_det_is_the_filters(separable, T):
    """``sample_stats["log_abs_det"]`` is ``T·log|A(ρ)|`` at every draw, and a count
    model's ``log_likelihood`` does not have it."""
    import arviz as az

    data = _small_negbin_flow(seed=4)
    y, X = np.tile(data["y_vec"], T), np.tile(data["X"], (T, 1))
    model = SARNegBinFlow(y, X, data["G"], T=T, separable=separable)
    rd = np.array([[0.3, 0.1, -0.2], [0.25, 0.0, 0.4]])
    ro = np.array([[0.2, -0.3, 0.15], [0.05, 0.35, -0.1]])
    rw = -rd * ro if separable else np.full((2, 3), 0.1)
    idata = az.from_dict({"posterior": {"rho_d": rd, "rho_o": ro, "rho_w": rw}})
    model._record_log_abs_det(idata)
    assert "log_likelihood" not in idata.children
    lam = np.linalg.eigvals(model._W_sparse.toarray())
    a, b = lam[:, None], lam[None, :]
    exact = [
        T * np.log(np.abs(1.0 - o * a - d * b - w * a * b)).sum()
        for d, o, w in zip(rd.ravel(), ro.ravel(), rw.ravel(), strict=True)
    ]
    np.testing.assert_allclose(
        idata.sample_stats["log_abs_det"], np.reshape(exact, (2, 3)), atol=1e-4
    )


@pytest.mark.parametrize("separable", [False, True])
def test_failing_log_abs_det_diagnostic_keeps_the_posterior(monkeypatch, separable):
    """The diagnostic runs after the chains: its failure warns, once, and the
    finished posterior is returned without ``log_abs_det``."""
    import warnings

    def fail(self, posterior):
        raise RuntimeError("out of memory in the symbolic factorization")

    monkeypatch.setattr(SARNegBinFlow, "_logdet_draws", fail)
    data = _small_negbin_flow(seed=2)
    model = SARNegBinFlow(data["y_vec"], data["X"], data["G"], separable=separable)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        idata = model.fit(draws=20, tune=20, chains=2, progressbar=False, random_seed=0)
    hits = [w for w in caught if "log|A| diagnostic failed" in str(w.message)]
    assert len(hits) == 1
    assert idata.posterior["rho_d"].shape == (2, 20)
    assert "sample_stats" not in idata.children or (
        "log_abs_det" not in idata.sample_stats
    )


# ---------------------------------------------------------------------------
# Origin and destination levels outside the filter
# ---------------------------------------------------------------------------


def _od_data(n=12, seed=5):
    """A doubly constrained flow whose absorbed columns carry no effect.

    The fitted levels absorb the filtered origin and destination attribute
    effects; with those zero they estimate the simulated levels themselves.
    """
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(
        n=n, separable=True, rho_d=0.3, rho_o=0.2, alpha=3.0, seed=seed,
        beta_d=[0.0, 0.0], beta_o=[0.0, 0.0], origin_effect_sd=0.8,
        destination_effect_sd=0.6,
    )  # fmt: skip


def _od_model(d, **kw):
    kw = {"origin_effects": "random", "destination_effects": "random", **kw}
    return SARNegBinFlow(
        d["y_vec"], d["X"], d["G"], separable=True, col_names=d["col_names"], **kw
    )


def test_od_levels_drop_the_columns_they_absorb():
    """The intercept and the attributes go; the impacts read them as NaN."""
    d = _od_data()
    with pytest.warns(UserWarning, match="absorbed by the origin and destination"):
        m = _od_model(d)
    assert m._feature_names == [
        "intra_indicator", "intra_x0", "intra_x1", "log_distance"
    ]  # fmt: skip
    with pytest.warns(UserWarning, match="absorbed"):
        origin_only = _od_model(d, destination_effects=None)
    assert "dest_x0" in origin_only._feature_names
    assert "orig_x0" not in origin_only._feature_names
    assert "intercept" not in origin_only._feature_names


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_od_levels_fit_and_predict(backend):
    import warnings

    import numpy as np

    d = _od_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _od_model(d)
    post = m.fit(
        draws=30, tune=30, chains=2, random_seed=0, progressbar=False, backend=backend
    ).posterior
    assert post["origin_effect"].dims[-1] == "origin"
    assert post["destination_effect"].shape[-1] == 12
    assert np.all(post["origin_effect_sd"].values > 0)
    pp = m.posterior_predictive(n_draws=5, random_seed=0)
    assert pp.shape == (5, 144) and np.all(pp >= 0)


def test_od_levels_refusals():
    d = _od_data(n=6)
    with pytest.raises(NotImplementedError, match="separable=True"):
        SARNegBinFlow(d["y_vec"], d["X"], d["G"], origin_effects="random")
    with pytest.raises(ValueError, match="'fixed' or 'random'"):
        _od_model(d, origin_effects="pooled")
    from neighbayes.models import SARPoissonFlow

    with pytest.raises(TypeError):
        SARPoissonFlow(d["y_vec"], d["X"], d["G"], origin_effects="random")
    with pytest.raises(NotImplementedError, match="random pair effects"):
        _fe_model(_panel(), pair_effects="random", origin_effects="random")


def test_od_levels_take_fixed_sides_and_period_effects():
    """Fixed origins carry the level; destinations and periods hold a baseline."""
    lv = _fe_model(
        _panel(), pair_effects=None, origin_effects="fixed",
        destination_effects="fixed",
    )._flow_levels()  # fmt: skip
    assert [(st.kind, st.flat) for st in lv.sets] == [
        ("origin", True), ("destination", True), ("period", False)
    ]  # fmt: skip
    assert [lv.baseline(i) for i in range(3)] == [False, True, True]


# ---------------------------------------------------------------------------
# Fixed pair effects: the fixed-effects static panel
# ---------------------------------------------------------------------------


def _panel(n=6, T=4, seed=1):
    """A separable NB flow panel with pair effects inside the filter.

    The fixed-effects panel nests it: ``A⁻¹C`` is one more time-invariant
    array, which the pair levels absorb.
    """
    from neighbayes.dgp import simulate_sar_negbin_flow

    p = simulate_sar_negbin_flow(
        n=n, T=T, seed=seed, separable=True, pair_effects="random", time_effects=True
    )
    return dict(p, T=T, n=n)


def _fe_model(p, **kw):
    import warnings

    kw = {"pair_effects": "fixed", "time_effects": True, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARNegBinFlow(
            p["y"], p["X"], p["G"], separable=True, T=p["T"],
            col_names=p["col_names"], **kw,
        )  # fmt: skip


def test_fixed_pairs_absorb_every_time_invariant_column():
    p = _panel()
    with pytest.warns(UserWarning, match="absorbed by the fixed pair effects"):
        m = SARNegBinFlow(
            p["y"], p["X"], p["G"], separable=True, T=4, pair_effects="fixed",
            time_effects=True, col_names=p["col_names"],
        )  # fmt: skip
    assert m._feature_names == [
        "dest_x0", "dest_x1", "orig_x0", "orig_x1", "intra_x0", "intra_x1"
    ]  # fmt: skip
    lv = m._flow_levels()
    assert [(st.kind, st.flat) for st in lv.sets] == [("pair", True), ("period", False)]


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_fixed_pairs_fit_and_predict(backend):
    import numpy as np

    m = _fe_model(_panel())
    post = m.fit(
        draws=30, tune=30, chains=2, random_seed=0, progressbar=False, backend=backend
    ).posterior
    assert post["pair_effect"].dims[-2:] == ("origin", "destination")
    assert post["time_effect"].dims[-1] == "time"
    assert post["time_effect"].shape[-1] == 3
    pp = m.posterior_predictive(n_draws=5, random_seed=0)
    assert pp.shape == (5, 144) and np.all(pp >= 0)


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_fixed_pairs_drop_masked_and_empty_pairs(backend):
    """A pair without a live count leaves the likelihood and predicts zeros."""
    import numpy as np

    p = _panel()
    m = _fe_model(p)
    diag = np.eye(6, dtype=bool)
    idata = m.fit(
        draws=30, tune=30, chains=2, random_seed=0, progressbar=False,
        backend=backend, cell_mask=~diag, idata_kwargs={"log_likelihood": True},
    )  # fmt: skip
    dead = diag | (p["y"].reshape(4, 6, 6).sum(axis=0) == 0)
    pe = idata.posterior["pair_effect"].values
    assert np.array_equal(np.isnan(pe).all(axis=(0, 1)), dead)
    assert np.all(np.isfinite(pe[..., ~dead]))
    ll = idata.log_likelihood["obs"].values.reshape(2, 30, 4, 6, 6)
    assert np.all(ll[..., dead] == 0.0)
    pp = m.posterior_predictive(n_draws=5, random_seed=0).reshape(5, 4, 6, 6)
    assert np.all(pp[..., dead] == 0.0)


def test_fixed_pairs_summarize_the_pair_effects():
    m = _fe_model(_panel())
    idata = m.fit(
        draws=30, tune=30, chains=2, random_seed=0, progressbar=False,
        backend="numpy", store_effects=False,
    )  # fmt: skip
    assert "pair_effect" not in idata.posterior
    assert idata["pair_effect_summary"]["mean"].shape == (6, 6)
    with pytest.raises(RuntimeError, match="store_effects=True"):
        m.posterior_predictive(n_draws=5)


def test_fixed_pairs_refusals():
    p = _panel()
    with pytest.raises(ValueError, match="one or the other"):
        _fe_model(p, origin_effects="random")
    with pytest.raises(NotImplementedError, match="separable=True"):
        SARNegBinFlow(
            p["y"], p["X"], p["G"], T=4, pair_effects="fixed",
            col_names=p["col_names"],
        )  # fmt: skip
    with pytest.raises(ValueError, match="mundlak"):
        _fe_model(p, mundlak=True)
    with pytest.raises(NotImplementedError, match="Gibbs sampler"):
        _fe_model(p).fit(sampler="nuts", draws=5, tune=5, chains=1, progressbar=False)
    from neighbayes.models import SARZINBFlow

    with pytest.raises(NotImplementedError, match="no fixed pair effects"):
        SARZINBFlow(
            p["y"], p["X"], p["G"], separable=True, T=4, pair_effects="fixed",
            col_names=p["col_names"],
        )  # fmt: skip


@pytest.mark.slow
@pytest.mark.requires_jax
def test_fixed_pairs_recover_the_panel():
    """ρ, the attribute effects and α, from the within-pair variation alone."""
    import arviz as az
    import numpy as np

    p = _panel(n=15, T=8, seed=3)
    post = (
        _fe_model(p)
        .fit(
            draws=1000,
            tune=1000,
            chains=4,
            random_seed=1,
            progressbar=False,
            backend="jax",
        )  # fmt: skip
        .posterior
    )
    truth = {"rho_d": 0.3, "rho_o": 0.2, "alpha": 2.0}
    for name, value in truth.items():
        v = post[name].values.ravel()
        assert abs(v.mean() - value) < 3.5 * v.std(), (name, v.mean(), v.std())
    beta = post["beta"].sel(coefficient=["dest_x0", "dest_x1", "orig_x0", "orig_x1"])
    z = (beta.mean(("chain", "draw")) - 1.0) / beta.std(("chain", "draw"))
    assert np.all(np.abs(z.values) < 3.5), z.values
    rhat = az.rhat(post.to_dataset()[["rho_d", "rho_o", "alpha", "beta"]])
    assert max(float(rhat[k].max()) for k in rhat.data_vars) < 1.05


@pytest.mark.slow
@pytest.mark.requires_jax
def test_od_levels_reproduce_the_margins():
    """The balancing factors reproduce the observed origin and destination totals.

    That is what makes them balancing factors: in the doubly constrained
    gravity model the fitted row and column totals match the observed ones,
    here nearly rather than exactly, the factors being pooled toward their
    prior.  (The levels themselves absorb the filtered design's row and
    column means as well, so they do not estimate the simulated factors alone.)
    """
    import warnings

    import arviz as az
    import numpy as np

    n = 30
    d = _od_data(n=n, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _od_model(d)
    post = m.fit(
        draws=1000, tune=1000, chains=4, random_seed=1, progressbar=False, backend="jax"
    ).posterior
    G = post["rho_d"].size
    rd, ro = post["rho_d"].values.ravel(), post["rho_o"].values.ravel()
    beta = post["beta"].values.reshape(G, -1)
    gam = post["origin_effect"].values.reshape(G, n)
    kap = post["destination_effect"].values.reshape(G, n)
    mu = np.mean(
        [
            np.exp(
                m._flow_eta(
                    {"rho_d": rd[i], "rho_o": ro[i], "rho_w": -rd[i] * ro[i]}, beta[i]
                ).reshape(n, n)
                + gam[i][:, None]
                + kap[i][None, :]
            )
            for i in np.linspace(0, G - 1, 200).astype(int)
        ],
        axis=0,
    )
    y = d["y_vec"].reshape(n, n)
    for axis in (1, 0):
        r = np.corrcoef(np.log(mu.sum(axis)), np.log(y.sum(axis) + 0.5))[0, 1]
        assert r > 0.95, (axis, r)
    rhat = az.rhat(post)
    for name in ("rho_d", "rho_o", "origin_effect_sd", "destination_effect_sd"):
        assert float(rhat[name]) < 1.05, name
