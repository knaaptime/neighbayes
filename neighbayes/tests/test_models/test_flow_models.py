"""Tests for neighbayes.models.flow and supporting logdet flow functions.

Smoke tests use small n=5 grids and minimal draws (100, chains=1) to keep
CI runtime reasonable.  Recovery tests use n=8.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes.models import SARFlow
from neighbayes.tests.helpers import SAMPLE_KWARGS


class TestFlowModelConstruction:
    def setup_method(self):
        from neighbayes.dgp import simulate_sar_flow

        self.n = 5
        self.N = self.n * self.n
        out = simulate_sar_flow(
            n=self.n,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=[1.0, -0.5],
            beta_o=[0.5, 0.3],
            sigma=1.0,
            seed=10,
        )
        self.G = out["G"]
        self.X_units = out["X_units"]
        self.design = out["design"]
        self.X = out["X"]
        self.col_names = out["col_names"]
        rng = np.random.default_rng(10)
        self.y_vec = rng.standard_normal(self.N)
        self.y_mat = self.y_vec.reshape(self.n, self.n)

    def test_sar_flow_builds_from_vec(self):
        from neighbayes.models.flow import SARFlow

        model = SARFlow(
            self.y_vec,
            self.X,
            self.G,
            col_names=self.col_names,
        )
        assert model._n == self.n
        assert model._N == self.N

    def test_sar_flow_builds_from_mat(self):
        from neighbayes.models.flow import SARFlow

        model = SARFlow(
            self.y_mat,
            self.X,
            self.G,
            col_names=self.col_names,
        )
        np.testing.assert_allclose(model._y, self.y_vec, atol=1e-12)

    def test_sar_flow_separable_builds(self):
        model = SARFlow(
            self.y_vec, self.X, self.G, separable=True, col_names=self.col_names
        )
        assert model._n == self.n

    def test_wrong_y_length_raises(self):
        from neighbayes.models.flow import SARFlow

        with pytest.raises(ValueError, match="y must have shape"):
            SARFlow(np.zeros(self.N + 1), self.X, self.G)

    def test_asymmetric_beta_shapes_work_in_dgp(self):
        """simulate_sar_flow should support beta_d and beta_o of different lengths."""
        from neighbayes.dgp import simulate_sar_flow

        data = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[1.0, 2.0],
            sigma=1.0,
            seed=0,
        )
        # Design matrix should have k_d=1 dest cols + k_o=2 orig cols + k_d=1 intra cols
        assert data["design"].k_d == 1
        assert data["design"].k_o == 2
        assert data["beta_d"].shape == (1,)
        assert data["beta_o"].shape == (2,)

    def test_unrestricted_pymc_model_has_the_jacobian(self):
        """The unrestricted SARFlow's NUTS model carries the flow Jacobian."""
        from neighbayes.models.flow import SARFlow

        model = SARFlow(
            self.y_vec,
            self.X,
            self.G,
            col_names=self.col_names,
        )
        assert "jacobian" in [p.name for p in model._build_pymc_model().potentials]


# ---------------------------------------------------------------------------
# DGP
# ---------------------------------------------------------------------------


class TestGenerateFlowData:
    def setup_method(self):
        self.n = 5

    def test_output_keys(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0, -0.5],
            beta_o=[0.5, 0.3],
            sigma=1.0,
            seed=0,
        )
        expected = {
            "y_vec",
            "y_mat",
            "X",
            "X_units",
            "col_names",
            "design",
            "W",
            "G",
            "rho_d",
            "rho_o",
            "rho_w",
            "sigma",
            "beta_d",
            "beta_o",
        }
        assert expected.issubset(set(out.keys()))

    def test_y_shapes(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=1,
        )
        assert out["y_vec"].shape == (self.n * self.n,)
        assert out["y_mat"].shape == (self.n, self.n)

    def test_y_vec_mat_consistency(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=2,
        )
        np.testing.assert_allclose(out["y_vec"], out["y_mat"].ravel(), atol=1e-12)

    def test_reproducibility(self):
        from neighbayes.dgp import simulate_sar_flow

        out1 = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=99,
        )
        out2 = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=99,
        )
        np.testing.assert_allclose(out1["y_vec"], out2["y_vec"], atol=1e-12)

    def test_different_seeds_differ(self):
        from neighbayes.dgp import simulate_sar_flow

        out1 = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=1,
        )
        out2 = simulate_sar_flow(
            n=self.n,
            rho_d=0.2,
            rho_o=0.2,
            rho_w=0.1,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=2,
        )
        assert not np.allclose(out1["y_vec"], out2["y_vec"])


class TestFlowDistributionDefault:
    """``distribution`` argument: default lognormal, opt-in normal."""

    n = 5
    kwargs = dict(
        rho_d=0.2, rho_o=0.2, rho_w=0.1, beta_d=[1.0], beta_o=[0.5], sigma=1.0, seed=11
    )

    def test_default_is_lognormal_positive(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(n=self.n, **self.kwargs)
        assert out["distribution"] == "lognormal"
        assert (out["y_vec"] > 0).all()
        np.testing.assert_allclose(np.log(out["y_vec"]), out["eta_vec"], atol=1e-10)
        np.testing.assert_allclose(out["eta_vec"], out["eta_mat"].ravel(), atol=1e-12)

    def test_normal_optin_matches_eta(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(n=self.n, distribution="normal", **self.kwargs)
        assert out["distribution"] == "normal"
        np.testing.assert_array_equal(out["y_vec"], out["eta_vec"])

    def test_invalid_distribution_raises(self):
        from neighbayes.dgp import simulate_sar_flow

        with pytest.raises(ValueError, match="distribution"):
            simulate_sar_flow(n=self.n, distribution="poisson", **self.kwargs)

    def test_panel_default_is_lognormal_positive(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=4,
            T=2,
            rho_d=0.2,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=0.5,
            seed=3,
        )
        assert out["distribution"] == "lognormal"
        assert out["params_true"]["distribution"] == "lognormal"
        assert (out["y"] > 0).all()
        np.testing.assert_allclose(np.log(out["y"]), out["eta"], atol=1e-10)


# ---------------------------------------------------------------------------
# Smoke fit tests (minimal draws — just check posterior shapes)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestSARFlowFitSmoke:
    """Minimal sampling smoke tests.  Marked slow; skipped in fast CI runs."""

    def setup_method(self):
        from neighbayes.dgp import simulate_sar_flow

        self.n = 5
        out = simulate_sar_flow(
            n=self.n,
            rho_d=0.25,
            rho_o=0.25,
            rho_w=0.10,
            beta_d=[1.0, -0.5],
            beta_o=[0.5, 0.3],
            sigma=1.0,
            seed=42,
        )
        self.G = out["G"]
        self.y = out["y_vec"]
        self.X = out["X"]  # (N, p) full O-D design matrix
        self.col_names = out["col_names"]

    def test_sar_flow_separable_fit_posterior_keys(self):
        model = SARFlow(
            self.y, self.X, self.G, separable=True, col_names=self.col_names
        )
        idata = model.fit(draws=50, tune=50, chains=1, progressbar=False, random_seed=0)
        posterior = idata.posterior
        assert "rho_d" in posterior
        assert "rho_o" in posterior
        assert "rho_w" in posterior

    def test_sar_flow_rho_d_o_w_in_unit_interval(self):
        """With Dirichlet prior, rho_d, rho_o, rho_w should stay in [0, 1]."""
        from neighbayes.models.flow import SARFlow

        model = SARFlow(
            self.y,
            self.X,
            self.G,
            col_names=self.col_names,
            nonnegative_dependence=True,
        )
        idata = model.fit(draws=50, tune=50, chains=1, progressbar=False, random_seed=0)
        rho_d = idata.posterior["rho_d"].values.ravel()
        rho_o = idata.posterior["rho_o"].values.ravel()
        rho_w = idata.posterior["rho_w"].values.ravel()
        assert (rho_d >= 0).all() and (rho_d <= 1).all()
        assert (rho_o >= 0).all() and (rho_o <= 1).all()
        assert (rho_w >= 0).all() and (rho_w <= 1).all()

    def test_sar_flow_inference_data_property(self):
        from neighbayes.models.flow import SARFlow

        model = SARFlow(
            self.y,
            self.X,
            self.G,
            col_names=self.col_names,
        )
        assert model.inference_data is None  # before fit
        model.fit(draws=30, tune=30, chains=1, progressbar=False, random_seed=0)
        assert model.inference_data is not None


# ---------------------------------------------------------------------------
# Effects accounting identity (small, fast)
# ---------------------------------------------------------------------------


class TestEffectsAccountingIdentity:
    """total = origin + destination + intra + network (per draw, per variable)."""

    def test_effects_sum_to_total(self):
        from neighbayes.dgp import simulate_sar_flow

        n = 4
        out = simulate_sar_flow(
            n=n,
            rho_d=0.3,
            rho_o=0.2,
            rho_w=-0.06,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=0.5,
            seed=7,
        )
        G = out["G"]
        model = SARFlow(
            out["y_vec"], out["X"], G, separable=True, col_names=out["col_names"]
        )
        # Use minimal posterior (mock-style: just run prior predictive)
        model.fit(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)
        effects = model._compute_impacts_posterior(draws=5)

        total = effects["total"]
        check = (
            effects["origin"]
            + effects["destination"]
            + effects["intraunit"]
            + effects["network"]
        )
        np.testing.assert_allclose(total, check, atol=1e-8)


# ---------------------------------------------------------------------------
# SparseFlowSolveOp unit tests
# ---------------------------------------------------------------------------


class TestSparseFlowSolveOp:
    """Forward pass matches scipy.sparse.linalg.spsolve; gradients are finite."""

    @pytest.fixture(autouse=True)
    def _build_op(self):
        from neighbayes._ops import SparseFlowSolveOp
        from neighbayes.dgp import simulate_sar_flow

        n = 4
        G = simulate_sar_flow(n=n, seed=0)["G"]
        W = G.sparse.astype(np.float64).tocsr()
        # Row-standardize
        row_sums = np.asarray(W.sum(axis=1)).ravel()
        W = sp.diags(1.0 / row_sums) @ W

        I_n = sp.eye(n, format="csr")
        I_N = sp.eye(n * n, format="csr")
        Wd = sp.kron(I_n, W, format="csr")
        Wo = sp.kron(W, I_n, format="csr")
        Ww = sp.kron(W, W, format="csr")

        self.n = n
        self.Wd = Wd
        self.Wo = Wo
        self.Ww = Ww
        self.I_N = I_N
        self.op = SparseFlowSolveOp(Wd, Wo, Ww)

    def test_forward_matches_scipy(self):
        """Op.perform output equals spsolve(A, b)."""
        import pytensor
        import pytensor.tensor as pt

        rho_d = pt.dscalar("rho_d")
        rho_o = pt.dscalar("rho_o")
        rho_w = pt.dscalar("rho_w")
        b = pt.dvector("b")
        eta = self.op(rho_d, rho_o, rho_w, b)
        fn = pytensor.function([rho_d, rho_o, rho_w, b], eta)

        rd, ro, rw = 0.2, 0.15, 0.05
        b_val = np.arange(1, self.n**2 + 1, dtype=np.float64)
        A = self.I_N - rd * self.Wd - ro * self.Wo - rw * self.Ww
        expected = sp.linalg.spsolve(A, b_val)

        result = fn(rd, ro, rw, b_val)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_gradient_rho_d_finite(self):
        """Gradient w.r.t. rho_d is finite and non-zero."""
        import pytensor
        import pytensor.tensor as pt

        rho_d = pt.dscalar("rho_d")
        rho_o = pt.dscalar("rho_o")
        rho_w = pt.dscalar("rho_w")
        b = pt.dvector("b")
        eta = self.op(rho_d, rho_o, rho_w, b)
        loss = eta.sum()
        g_rd = pt.grad(loss, rho_d)
        fn = pytensor.function([rho_d, rho_o, rho_w, b], g_rd)

        b_val = np.ones(self.n**2, dtype=np.float64)
        result = fn(0.2, 0.15, 0.05, b_val)
        assert np.isfinite(result)
        assert result != 0.0

    def test_gradient_b_matches_adjoint(self):
        """Gradient w.r.t. b equals (A^T)^{-1} ones."""
        import pytensor
        import pytensor.tensor as pt

        rho_d = pt.dscalar("rho_d")
        rho_o = pt.dscalar("rho_o")
        rho_w = pt.dscalar("rho_w")
        b = pt.dvector("b")
        eta = self.op(rho_d, rho_o, rho_w, b)
        loss = eta.sum()
        g_b = pt.grad(loss, b)
        fn = pytensor.function([rho_d, rho_o, rho_w, b], g_b)

        rd, ro, rw = 0.2, 0.15, 0.05
        b_val = np.ones(self.n**2, dtype=np.float64)
        # grad_b = (A^T)^{-1} g,  g = ones (because sum)
        A = self.I_N - rd * self.Wd - ro * self.Wo - rw * self.Ww
        expected = sp.linalg.spsolve(A.T.tocsr(), b_val)
        result = fn(rd, ro, rw, b_val)
        np.testing.assert_allclose(result, expected, rtol=1e-8)

    def test_distinct_op_instances_have_different_ids(self):
        """Two separate SparseFlowSolveOp instances get distinct _op_id values."""
        from neighbayes._ops import SparseFlowSolveOp

        op2 = SparseFlowSolveOp(self.Wd, self.Wo, self.Ww)
        assert self.op._op_id != op2._op_id


# ---------------------------------------------------------------------------
# Parameter recovery tests (slow — deselected by default)
# ---------------------------------------------------------------------------

# Flow-specific dimensions and true parameter values
FLOW_N = 8  # 64 O-D pairs — enough for reliable identification
RHO_D_TRUE = 0.25
RHO_O_TRUE = 0.25
RHO_W_TRUE = 0.10
BETA_D_TRUE = np.array([1.0, -0.5])
BETA_O_TRUE = np.array([0.5, 0.3])
SIGMA_TRUE = 1.0

# Separable-model true values — asymmetric so rho_d ≠ rho_o (breaks swap
# symmetry); rho_w = -0.4*0.3 = -0.12 provides clear identification signal
RHO_D_SEP_TRUE = 0.40
RHO_O_SEP_TRUE = 0.30
# Larger grid for separable: the bilinear rho_w=-rho_d*rho_o term creates a
# harder posterior surface — more obs improves identification reliably
FLOW_N_SEP = 12  # 144 O-D pairs (vs 64 for unrestricted model)

# Tolerances — wider than standard panel models because 3 spatial
# parameters are harder to identify simultaneously
ABS_TOL_RHO = 0.20
ABS_TOL_RHO_SEP = 0.25  # separable model: slightly wider
ABS_TOL_BETA = 0.35
ABS_TOL_SIGMA = 0.35


# ---------------------------------------------------------------------------
# Smoke tests: SARFlowSeparable with alternative logdet methods
# ---------------------------------------------------------------------------


class TestSARFlowSeparableLogdetMethods:
    """SARFlowSeparable fits without error for each logdet method."""

    @pytest.fixture(params=[("eigenvalue", "auto"), ("cheb", "auto")], scope="class")
    def fitted_model(self, request):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=5,
            rho_d=0.3,
            rho_o=0.2,
            rho_w=-0.06,
            beta_d=np.array([0.5, -0.3]),
            beta_o=np.array([0.4, 0.2]),
            sigma=1.0,
            seed=0,
        )
        G = out["G"]
        model = SARFlow(
            out["y_vec"],
            out["X"],
            G,
            separable=True,
            col_names=out["col_names"],
            logdet_method=request.param[0],
            logdet_decomp=request.param[1],
        )
        idata = model.fit(**{**SAMPLE_KWARGS, "draws": 50, "tune": 50, "chains": 1})
        return idata, request.param

    def test_posterior_has_rho_o(self, fitted_model):
        idata, _ = fitted_model
        assert "rho_o" in idata.posterior

    def test_rho_w_is_deterministic(self, fitted_model):
        idata, _ = fitted_model
        assert "rho_w" in idata.posterior

    def test_beta_shape(self, fitted_model):
        idata, _ = fitted_model
        assert idata.posterior["beta"].shape[-1] > 0

    def test_invalid_method_raises(self):
        import pytest

        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=4,
            rho_d=0.2,
            rho_o=0.1,
            rho_w=-0.02,
            beta_d=np.array([1.0]),
            beta_o=np.array([0.5]),
            sigma=1.0,
            seed=1,
        )
        G = out["G"]
        for separable, method in ((True, "resolvent"), (False, "cheb")):
            with pytest.raises(ValueError, match="logdet_method"):
                SARFlow(
                    out["y_vec"],
                    out["X"],
                    G,
                    separable=separable,
                    col_names=out["col_names"],
                    logdet_method=method,
                )

    def test_the_unrestricted_gibbs_sampler_refuses_what_it_ignores(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=4, rho_d=0.2, rho_o=0.1, rho_w=0.0, beta_d=[1.0], beta_o=[0.5], seed=1
        )
        model = SARFlow(out["y_vec"], out["X"], out["G"], col_names=out["col_names"])
        with pytest.raises(ValueError, match="backend='jax' is not supported"):
            model.fit(draws=5, tune=5, chains=1, backend="jax", progressbar=False)
        with pytest.raises(TypeError, match="target_accept"):
            model.fit(draws=5, tune=5, chains=1, target_accept=0.9, progressbar=False)


@pytest.mark.slow
class TestSARFlowRecovery:
    """SARFlow posterior means should be close to true DGP values."""

    @pytest.fixture(scope="class")
    def fitted_sar_flow(self):
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models.flow import SARFlow

        out = simulate_sar_flow(
            n=FLOW_N,
            rho_d=RHO_D_TRUE,
            rho_o=RHO_O_TRUE,
            rho_w=RHO_W_TRUE,
            beta_d=BETA_D_TRUE,
            beta_o=BETA_O_TRUE,
            sigma=SIGMA_TRUE,
            seed=42,
        )
        G = out["G"]
        # Default DGP is lognormal; SARFlow has Gaussian likelihood, so fit on
        # the latent scale.  np.log(y_vec) == eta_vec by construction.
        model = SARFlow(
            np.log(out["y_vec"]),
            out["X"],
            G,
            col_names=out["col_names"],
            nonnegative_dependence=True,
        )
        idata = model.fit(**SAMPLE_KWARGS)
        return idata

    def test_sar_flow_recovers_rho_d(self, fitted_sar_flow):
        rho_hat = float(fitted_sar_flow.posterior["rho_d"].mean())
        assert abs(rho_hat - RHO_D_TRUE) < ABS_TOL_RHO, (
            f"SARFlow rho_d: expected ≈{RHO_D_TRUE}, got {rho_hat:.3f}"
        )

    def test_sar_flow_recovers_rho_o(self, fitted_sar_flow):
        rho_hat = float(fitted_sar_flow.posterior["rho_o"].mean())
        assert abs(rho_hat - RHO_O_TRUE) < ABS_TOL_RHO, (
            f"SARFlow rho_o: expected ≈{RHO_O_TRUE}, got {rho_hat:.3f}"
        )

    def test_sar_flow_recovers_rho_w(self, fitted_sar_flow):
        rho_hat = float(fitted_sar_flow.posterior["rho_w"].mean())
        assert abs(rho_hat - RHO_W_TRUE) < ABS_TOL_RHO, (
            f"SARFlow rho_w: expected ≈{RHO_W_TRUE}, got {rho_hat:.3f}"
        )

    def test_sar_flow_recovers_sigma(self, fitted_sar_flow):
        sigma_hat = float(fitted_sar_flow.posterior["sigma"].mean())
        assert abs(sigma_hat - SIGMA_TRUE) < ABS_TOL_SIGMA, (
            f"SARFlow sigma: expected ≈{SIGMA_TRUE}, got {sigma_hat:.3f}"
        )


@pytest.mark.slow
class TestSARFlowSeparableRecovery:
    """SARFlowSeparable posterior means should be close to true DGP values."""

    @pytest.fixture(scope="class")
    def fitted_separable(self):
        from neighbayes.dgp import simulate_sar_flow

        out = simulate_sar_flow(
            n=FLOW_N_SEP,
            rho_d=RHO_D_SEP_TRUE,
            rho_o=RHO_O_SEP_TRUE,
            beta_d=BETA_D_TRUE,
            beta_o=BETA_O_TRUE,
            sigma=SIGMA_TRUE,
            seed=42,
            separable=True,
        )
        G = out["G"]
        # Default DGP is lognormal; fit on the latent (log) scale.
        model = SARFlow(
            np.log(out["y_vec"]),
            out["X"],
            G,
            separable=True,
            col_names=out["col_names"],
        )
        idata = model.fit(**SAMPLE_KWARGS)
        return idata

    def test_separable_recovers_rho_d(self, fitted_separable):
        rho_hat = float(fitted_separable.posterior["rho_d"].mean())
        assert abs(rho_hat - RHO_D_SEP_TRUE) < ABS_TOL_RHO_SEP, (
            f"SARFlowSeparable rho_d: expected ≈{RHO_D_SEP_TRUE}, got {rho_hat:.3f}"
        )

    def test_separable_recovers_rho_o(self, fitted_separable):
        rho_hat = float(fitted_separable.posterior["rho_o"].mean())
        assert abs(rho_hat - RHO_O_SEP_TRUE) < ABS_TOL_RHO_SEP, (
            f"SARFlowSeparable rho_o: expected ≈{RHO_O_SEP_TRUE}, got {rho_hat:.3f}"
        )


# ---------------------------------------------------------------------------
# kron_solve_matrix
# ---------------------------------------------------------------------------


class TestKronSolveUtilities:
    """kron_solve_matrix matches the scipy solve of the full system."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        from neighbayes._sparse_lu import kron_solve_matrix

        self.kron_solve_matrix = kron_solve_matrix

        rng = np.random.default_rng(42)
        self.n = 6
        N = self.n**2
        W_dense = rng.random((self.n, self.n))
        W_dense /= W_dense.sum(axis=1, keepdims=True)
        self.W = sp.csr_matrix(W_dense)
        I_n = sp.eye(self.n, format="csr", dtype=np.float64)
        rd, ro = 0.3, 0.4
        self.Ld = (I_n - rd * self.W).tocsr()
        self.Lo = (I_n - ro * self.W).tocsr()
        # Full N×N system matrix for reference
        Wd = sp.kron(sp.eye(self.n), self.W, format="csr")
        Wo = sp.kron(self.W, sp.eye(self.n), format="csr")
        Ww = sp.kron(self.W, self.W, format="csr")
        self.A = sp.eye(N, format="csr") - rd * Wd - ro * Wo + rd * ro * Ww
        self.B = rng.random((N, 4))

    def test_kron_solve_matrix_matches_scipy(self):
        H_ref = sp.linalg.spsolve(self.A, self.B)
        H_kron = self.kron_solve_matrix(self.Lo, self.Ld, self.B, self.n)
        np.testing.assert_allclose(H_kron, H_ref, atol=1e-10)


# ---------------------------------------------------------------------------
# Public impacts + posterior_predictive (Phase 3.3)
# ---------------------------------------------------------------------------


class TestFlowSpatialEffectsAndPPC:
    @pytest.fixture(scope="class")
    def fitted(self):
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models.flow import SARFlow

        n = 5
        data = simulate_sar_flow(
            n=n,
            rho_d=0.2,
            rho_o=0.15,
            rho_w=0.1,
            beta_d=[1.0, -0.5],
            beta_o=[0.5, 0.2],
            sigma=1.0,
            seed=11,
        )
        model = SARFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        model.fit(draws=40, tune=40, chains=1, progressbar=False, random_seed=0)
        return model

    def test_impacts_returns_dataframe(self, fitted):
        df = fitted.impacts()
        assert df.index.names == ["predictor", "side", "effect"]
        assert {"mean", "ci_lower", "ci_upper", "bayes_pvalue"} <= set(df.columns)
        # Five effect labels per predictor.
        effects = set(df.index.get_level_values("effect"))
        assert effects == {"origin", "destination", "intraunit", "network", "total"}

    def test_impacts_return_samples(self, fitted):
        df, samples = fitted.impacts(return_posterior_samples=True)
        for key in ["origin", "destination", "intraunit", "network", "total"]:
            arr = samples[key]
            assert arr.ndim == 2
            assert arr.shape[1] == fitted._k_d

    def test_posterior_predictive_shape(self, fitted):
        y_rep = fitted.posterior_predictive(n_draws=10, random_seed=3)
        assert y_rep.shape == (10, fitted._N)
        assert np.all(np.isfinite(y_rep))

    def test_posterior_predictive_reproducible(self, fitted):
        a = fitted.posterior_predictive(n_draws=5, random_seed=7)
        b = fitted.posterior_predictive(n_draws=5, random_seed=7)
        np.testing.assert_allclose(a, b)


class TestFlowPanelSpatialEffectsAndPPC:
    """Smoke + correctness tests for the flow panels' public API."""

    @pytest.fixture(scope="class")
    def fitted_panel(self):
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.graph import flow_design_matrix

        n = 4
        T = 3
        G = simulate_sar_flow(n=n, seed=0)["G"]
        rng = np.random.default_rng(5)
        y_list, X_list = [], []
        col_names = None
        for _ in range(T):
            Xr = rng.standard_normal((n, 1))
            d = flow_design_matrix(Xr)
            if col_names is None:
                col_names = d.feature_names
            X_list.append(d.combined)
            y_list.append(rng.standard_normal(n * n))
        y = np.concatenate(y_list)
        X = np.vstack(X_list)
        model = SARFlow(
            y=y,
            W=G,
            X=X,
            T=T,
            col_names=col_names,
        )
        model.fit(draws=30, tune=30, chains=1, progressbar=False, random_seed=0)
        return model

    def test_panel_impacts_dataframe(self, fitted_panel):
        df = fitted_panel.impacts()
        assert df.index.names == ["predictor", "side", "effect"]
        effects = set(df.index.get_level_values("effect"))
        assert effects == {"origin", "destination", "intraunit", "network", "total"}

    def test_panel_total_identity(self, fitted_panel):
        df, samples = fitted_panel.impacts(return_posterior_samples=True)
        s = (
            samples["origin"]
            + samples["destination"]
            + samples["intraunit"]
            + samples["network"]
        )
        np.testing.assert_allclose(samples["total"], s, atol=1e-10)

    def test_panel_posterior_predictive(self, fitted_panel):
        y_rep = fitted_panel.posterior_predictive(n_draws=5, random_seed=11)
        assert y_rep.shape == (5, fitted_panel._N * fitted_panel._T)
        assert np.all(np.isfinite(y_rep))


# ---------------------------------------------------------------------------
# Phase 4: Thomas-Agnan & LeSage (2014) enhancements
# ---------------------------------------------------------------------------


class TestFlowEffectsAsymmetricAndIntra:
    """Tests for the new asymmetric Xo/Xd shocks and beta_intra contribution."""

    def test_asymmetric_design_separate_mode(self):
        """Asymmetric Xo!=Xd auto-detects to 'separate' mode and reports both sides."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.graph import flow_design_matrix
        from neighbayes.models.flow import SARFlow

        n = 4
        rng = np.random.default_rng(0)
        Xd = rng.standard_normal((n, 1))
        Xo = rng.standard_normal((n, 1))  # different from Xd

        data = simulate_sar_flow(
            n=n,
            rho_d=0.1,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=1,
        )
        G = data["G"]
        # Override design with asymmetric Xo!=Xd
        design = flow_design_matrix(Xd, Xo, col_names=["x"])
        model = SARFlow(
            data["y_vec"],
            design.combined,
            G,
            col_names=design.feature_names,
        )
        assert model._shared_od_covariates is False
        model.fit(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)
        df = model.impacts()  # auto -> separate
        sides = set(df.index.get_level_values("side"))
        assert sides == {"dest", "orig"}

    def test_combined_mode_matches_dest_plus_orig(self):
        """mode='combined' equals the sum of per-side rows from mode='separate'."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models.flow import SARFlow

        n = 4
        data = simulate_sar_flow(
            n=n,
            rho_d=0.15,
            rho_o=0.1,
            rho_w=0.05,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=1.0,
            seed=2,
        )
        model = SARFlow(
            data["y_vec"],
            data["X"],
            data["G"],
            col_names=data["col_names"],
        )
        model.fit(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)
        df_combined = model.impacts(mode="combined")
        df_separate = model.impacts(mode="separate")

        for eff in ("origin", "destination", "intraunit", "network", "total"):
            cmean = df_combined.xs(eff, level="effect")["mean"].iloc[0]
            d = df_separate.xs(("dest", eff), level=("side", "effect"))["mean"].iloc[0]
            o = df_separate.xs(("orig", eff), level=("side", "effect"))["mean"].iloc[0]
            assert np.isclose(cmean, d + o, atol=1e-10)


class TestOLSFlowEffects:
    """Tests for the new non-spatial OLSFlow gravity baseline."""

    def test_olsflow_fits_and_effects_table_83_1(self):
        """OLSFlow analytic effects: TE = βd + βo, NE = 0, IE = (βd+βo+β_intra)/n."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models.flow import OLSFlow

        n = 5
        # ρ = 0 in the DGP so the OLS model is correctly specified.
        data = simulate_sar_flow(
            n=n,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=0.1,
            seed=0,
        )
        # DGP defaults to lognormal; OLS fit on the latent (log) scale.
        model = OLSFlow(
            np.log(data["y_vec"]), data["X"], data["G"], col_names=data["col_names"]
        )
        model.fit(draws=40, tune=40, chains=1, progressbar=False, random_seed=0)
        df = model.impacts(mode="combined")

        # NE = 0 exactly (closed form).
        assert np.isclose(df.xs("network", level="effect")["mean"].iloc[0], 0.0)
        # TE close to βd + βo (sampling-noise tolerance).
        te = df.xs("total", level="effect")["mean"].iloc[0]
        assert np.isclose(te, 1.0 + 0.5, atol=0.2)
        # IE = (TE + β_intra)/n with β_intra ≈ 0 in the DGP.
        ie = df.xs("intraunit", level="effect")["mean"].iloc[0]
        assert np.isclose(ie, te / n, atol=0.1)

    def test_olsflow_posterior_predictive_shape(self):
        """OLSFlow posterior_predictive returns (n_draws, N) finite values."""
        from neighbayes.dgp import simulate_sar_flow
        from neighbayes.models.flow import OLSFlow

        n = 4
        data = simulate_sar_flow(
            n=n,
            rho_d=0.0,
            rho_o=0.0,
            rho_w=0.0,
            beta_d=[1.0],
            beta_o=[0.5],
            sigma=0.5,
            seed=1,
        )
        model = OLSFlow(
            data["y_vec"], data["X"], data["G"], col_names=data["col_names"]
        )
        model.fit(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)
        y_rep = model.posterior_predictive(n_draws=5, random_seed=3)
        assert y_rep.shape == (5, n * n)
        assert np.all(np.isfinite(y_rep))


# ---------------------------------------------------------------------------
# Pointwise log-likelihood (with Jacobian correction)
# ---------------------------------------------------------------------------


class TestFlowLogLikelihood:
    """Verify ``log_likelihood`` group is attached and usable for model
    comparison via ``az.loo`` / ``az.compare``."""

    def setup_method(self):
        from neighbayes.dgp import simulate_sar_flow, simulate_sar_negbin_flow

        self.n = 5
        self.gauss = simulate_sar_flow(
            n=self.n,
            rho_d=0.20,
            rho_o=0.20,
            rho_w=0.05,
            beta_d=[1.0, -0.5],
            beta_o=[0.5, 0.3],
            sigma=1.0,
            seed=0,
        )
        self.G = self.gauss["G"]
        self.poi = simulate_sar_negbin_flow(n=self.n, k=2, seed=0)

    def _check_loo(self, idata):
        import arviz as az

        assert hasattr(idata, "log_likelihood")
        assert "obs" in idata.log_likelihood.data_vars
        ll = idata.log_likelihood["obs"].values
        assert ll.shape[2] == self.n * self.n  # N obs
        assert np.isfinite(ll).all()
        loo = az.loo(idata)
        assert np.isfinite(loo.elpd)

    def test_sar_flow_loglik(self):
        from neighbayes.models.flow import SARFlow

        m = SARFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            col_names=self.gauss["col_names"],
            nonnegative_dependence=True,
        )
        idata = m.fit(
            draws=30,
            tune=30,
            chains=1,
            progressbar=False,
            random_seed=0,
            idata_kwargs={"log_likelihood": True},
        )
        self._check_loo(idata)

    def test_sar_flow_separable_loglik(self):
        m = SARFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            separable=True,
            col_names=self.gauss["col_names"],
        )
        idata = m.fit(
            draws=30,
            tune=30,
            chains=1,
            progressbar=False,
            random_seed=0,
            idata_kwargs={"log_likelihood": True},
        )
        self._check_loo(idata)

    def test_ols_flow_loglik(self):
        from neighbayes.models.flow import OLSFlow

        m = OLSFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            col_names=self.gauss["col_names"],
        )
        idata = m.fit(
            draws=30,
            tune=30,
            chains=1,
            progressbar=False,
            random_seed=0,
            idata_kwargs={"log_likelihood": True},
        )
        self._check_loo(idata)

    def test_compare_flow_models(self):
        """az.compare runs across SARFlow/SARFlowSeparable/OLSFlow."""
        import arviz as az

        from neighbayes.models.flow import OLSFlow, SARFlow

        m_sar = SARFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            col_names=self.gauss["col_names"],
            nonnegative_dependence=True,
        )
        m_sep = SARFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            separable=True,
            col_names=self.gauss["col_names"],
        )
        m_ols = OLSFlow(
            self.gauss["y_vec"],
            self.gauss["X"],
            self.G,
            col_names=self.gauss["col_names"],
        )
        kw = dict(
            draws=40,
            tune=40,
            chains=1,
            progressbar=False,
            random_seed=0,
            idata_kwargs={"log_likelihood": True},
        )
        idata_sar = m_sar.fit(**kw)
        idata_sep = m_sep.fit(**kw)
        idata_ols = m_ols.fit(**kw)
        comp = az.compare({"sar": idata_sar, "sep": idata_sep, "ols": idata_ols})
        assert "rank" in comp.columns
        assert len(comp) == 3
