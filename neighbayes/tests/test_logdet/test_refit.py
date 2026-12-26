"""Tests for the warmup-adaptive Jacobian refit.

The refit rebuilds the log-determinant interpolant on the ρ range a warmed-up
sampler actually explores.  Two things have to hold for that to be sound:

1. the refit must not move the posterior — it is an adaptation, not a change of
   model, so any shift must be within Monte Carlo error; and
2. it narrows the interpolant's domain, and a Chebyshev series diverges outside
   its interval, so the sampler's support must follow it and the truncation must
   be reported rather than silent.

The tests below cover both, plus the mechanics that make the refit worth doing:
a window built from draws, fixed-shape JAX parameters so the swap costs no
recompilation, and the guards that decline to refit when it would not pay.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes._logdet._refit import (
    REFITTABLE_METHODS,
    LogdetRefitter,
    RefitWindow,
    boundary_warning,
    refit_window,
)


def _rook(side: int) -> sp.csr_matrix:
    n = side * side
    rows, cols = [], []
    for i in range(side):
        for j in range(side):
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < side and 0 <= nj < side:
                    rows.append(i * side + j)
                    cols.append(ni * side + nj)
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sp.csr_matrix(sp.diags(1.0 / deg) @ A)


def _knn(n: int = 400, k: int = 4, seed: int = 0) -> sp.csr_matrix:
    """Directed graph — routed to AAA, where Cholesky is unavailable."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n), k)
    cols = np.concatenate(
        [
            rng.choice(np.delete(np.arange(n), i), size=k, replace=False)
            for i in range(n)
        ]
    )
    A = sp.coo_matrix((np.ones(n * k), (rows, cols)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sp.csr_matrix(sp.diags(1.0 / deg) @ A)


def _fit(refitter, lo, hi, cap=None):
    """The refitter's log-determinant on one window."""
    return refitter._fit(lo, hi, cap=cap)


@pytest.fixture(scope="module")
def W():
    return _rook(30)


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------


class TestRefitWindow:
    def test_spans_draws_plus_padding(self):
        rng = np.random.default_rng(0)
        draws = 0.6 + 0.01 * rng.standard_normal(500)
        lo, hi = refit_window(draws, 0.0, 0.95, pad_sd=10.0)
        assert lo < draws.min() and hi > draws.max()
        # 10 sd of padding on each side, sd ≈ 0.01
        assert 0.08 < draws.min() - lo < 0.12
        assert 0.08 < hi - draws.max() < 0.12

    def test_never_exceeds_the_prior(self):
        rng = np.random.default_rng(0)
        draws = 0.6 + 0.05 * rng.standard_normal(500)  # padding would run past 0.95
        lo, hi = refit_window(draws, 0.3, 0.95, pad_sd=10.0)
        assert lo >= 0.3 and hi <= 0.95

    def test_clamped_away_from_the_singularities(self):
        rng = np.random.default_rng(0)
        draws = 0.9 + 0.05 * rng.standard_normal(500)
        lo, hi = refit_window(draws, -1.0, 1.0, pad_sd=10.0)
        assert lo >= -0.99 and hi <= 0.99

    @pytest.mark.parametrize(
        "draws",
        [
            np.array([]),
            np.full(500, 0.6),  # stuck chain: no spread to build a window from
            np.array([0.6] * 5),  # too few draws
            np.array([np.nan] * 100),
        ],
        ids=["empty", "degenerate", "too-few", "all-nan"],
    )
    def test_declines_on_unusable_draws(self, draws):
        """Better to keep the prior interval than to refit onto nothing."""
        assert refit_window(draws, 0.0, 0.95) is None


class TestBoundaryWarning:
    def _win(self, lo, hi, prior=(0.0, 0.95)):
        return RefitWindow(
            rho_min=lo,
            rho_max=hi,
            order=8,
            n_warmup_draws=500,
            pad_sd=10.0,
            prior_min=prior[0],
            prior_max=prior[1],
        )

    def test_silent_when_draws_sit_well_inside(self):
        rng = np.random.default_rng(0)
        draws = 0.6 + 0.01 * rng.standard_normal(2000)
        assert boundary_warning(draws, self._win(0.4, 0.8)) is None

    def test_fires_when_draws_reach_a_truncated_edge(self):
        rng = np.random.default_rng(0)
        draws = 0.6 + 0.01 * rng.standard_normal(2000)
        msg = boundary_warning(draws, self._win(0.4, 0.62))
        assert msg is not None and "upper edge" in msg
        assert "logdet_adapt" in msg  # tells the user what to change

    def test_silent_at_an_edge_that_is_the_prior_bound(self):
        """The prior always truncated there; the refit changed nothing."""
        rng = np.random.default_rng(0)
        draws = 0.94 + 0.005 * rng.standard_normal(2000)
        assert boundary_warning(draws, self._win(0.8, 0.95)) is None


# ---------------------------------------------------------------------------
# Refitter
# ---------------------------------------------------------------------------


class TestRefitter:
    def test_only_interval_owning_methods_are_supported(self, W):
        for method in ("chol_cheb", "lu_aaa"):
            assert LogdetRefitter(W, method).supported
            assert method in REFITTABLE_METHODS
        for method in ("eigenvalue", "stoch_cheb"):
            assert not LogdetRefitter(W, method).supported

    def test_construction_does_no_work(self, W):
        """A run that never reaches the refit point must not pay for one."""
        r = LogdetRefitter(W, "chol_cheb")
        assert r._context is None

    def test_declines_when_the_window_is_not_narrower(self, W):
        r = LogdetRefitter(W, "chol_cheb")
        assert not r.worth_refitting(0.0, 0.94, 0.0, 0.95)
        assert r.worth_refitting(0.5, 0.7, 0.0, 0.95)

    def test_refit_is_exact_over_its_window(self, W):
        """The point of the refit: near-roundoff accuracy where ρ actually lives."""
        from sksparse.cholmod import cho_factor

        from neighbayes._logdet import fit_key
        from neighbayes._logdet._chol_cheb import _d_symmetrize

        lo, hi = 0.55, 0.68
        n = W.shape[0]
        W_sym = _d_symmetrize(sp.csr_matrix(W))
        eye = sp.eye(n, format="csc")

        def exact(r):
            return float(cho_factor(sp.csc_matrix(eye - r * W_sym)).logdet())

        grid = np.linspace(lo, hi, 25)
        truth = np.array([exact(r) for r in grid])

        base = fit_key(W, "chol_cheb", 0.0, 0.95).values(grid) - truth
        refit = _fit(LogdetRefitter(W, "chol_cheb"), lo, hi)
        got = refit.values(grid) - truth

        # The tilt — the variation of the error across the window — is what
        # moves a posterior; a constant offset cancels.
        tilt_base = base.max() - base.min()
        tilt_refit = got.max() - got.min()
        assert tilt_refit < tilt_base / 100.0
        assert (refit.rho_min, refit.rho_max) == pytest.approx((lo, hi))

    def test_T_scales_the_panel_jacobian(self, W):
        one, three = (
            _fit(LogdetRefitter(W, "chol_cheb", T=T), 0.5, 0.7) for T in (1, 3)
        )
        assert three.value(0.6) == pytest.approx(3.0 * one.value(0.6))

    @pytest.mark.parametrize("method", ["lu_aaa", "lu_cheb"])
    def test_refit_on_directed_weights(self, method):
        W_dir = _knn()
        grid = np.linspace(0.51, 0.69, 13)
        eye = np.eye(W_dir.shape[0])
        exact = [np.linalg.slogdet(eye - r * W_dir.toarray())[1] for r in grid]
        refit = _fit(LogdetRefitter(W_dir, method), 0.5, 0.7)
        np.testing.assert_allclose(refit.values(grid), exact, atol=1e-7)

    def test_context_is_reused_across_refits(self, W):
        """The symbolic analysis is paid once, however many windows are fitted."""
        r = LogdetRefitter(W, "chol_cheb")
        _fit(r, 0.4, 0.8)
        ctx = r._context
        _fit(r, 0.55, 0.65)
        assert r._context is ctx


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------


class TestCapacity:
    """JAX parameters keep one shape across refits, so the compiled step stays valid."""

    @pytest.mark.parametrize("method", ["chol_cheb", "lu_aaa"])
    def test_every_window_fits_one_shape(self, W, method):
        pytest.importorskip("jax")
        r = LogdetRefitter(W if method == "chol_cheb" else _knn(), method)
        cap = r.capacity(0.0, 0.95)
        shapes = {
            tuple(a.shape for a in _fit(r, lo, hi, cap).jax_params(cap))
            for lo, hi in [(0.0, 0.95), (0.4, 0.8), (0.58, 0.62)]
        }
        assert len(shapes) == 1

    def test_capacity_bounds_every_window(self, W):
        """Any sub-interval of the prior must fit; otherwise the refit would raise."""
        r = LogdetRefitter(W, "chol_cheb")
        cap = r.capacity(-0.99, 0.99)
        for lo, hi in [(-0.99, 0.99), (-0.5, 0.9), (0.1, 0.8), (0.59, 0.61)]:
            assert _fit(r, lo, hi, cap).order <= cap

    @pytest.mark.parametrize("cap", [4, 8, 20])
    def test_capacity_caps_the_order(self, W, cap):
        """A refit never asks for more terms than the run without one would use.

        The window is a sub-interval of the prior, so at equal order the refit is
        the more accurate fit.
        """
        assert _fit(LogdetRefitter(W, "chol_cheb"), -0.99, 0.99, cap).order <= cap
