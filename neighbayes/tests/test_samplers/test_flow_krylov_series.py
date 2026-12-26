"""The flow samplers' Krylov series: its center, its radius, and its JAX form.

The unrestricted flow samplers evaluate ``U(ρ_k) = A(ρ)⁻¹X`` as a Taylor series
about the ρ_k its basis was built at, ``U(ρ_c + Δρ) ≈ Σ_j Δρ^j V_j``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp


def _ring_W(n):
    W = sp.lil_matrix((n, n))
    for i in range(n):
        W[i, (i + 1) % n] = 1.0
        W[i, (i - 1) % n] = 1.0
    W = sp.csr_matrix(W)
    return (sp.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W).tocsc()


def _exact_U(rho, W, X):
    n = X.shape[0]
    return sp.linalg.spsolve((sp.eye(n) - rho * W).tocsc(), X)


@pytest.mark.requires_jax
def test_the_jax_series_matches_a_direct_solve():
    """The flow sweep's basis and its Horner evaluation, against ``(I − ρW)⁻¹X``."""
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from neighbayes._jax_dispatch import ensure_x64
    from neighbayes.samplers._utils._sparsax_lu import bind_sar_solve, sar_lu
    from neighbayes.samplers.negbin_reduced._flow_jax import (
        _eval_basis,
        _krylov_basis,
        _series_radius,
    )

    ensure_x64()
    W, rho_c = _ring_W(300), 0.3
    X = np.random.default_rng(3).standard_normal((300, 3))
    lu_solve, arrays = sar_lu(sp.csr_matrix(W))
    solve = bind_sar_solve(lu_solve, arrays)
    V = _krylov_basis(
        lambda rhs: solve(rho_c, rhs), jnp.asarray(X), jnp.asarray(W.toarray()), 12
    )
    assert V.shape == (13, 300, 3)
    assert 0.1 < float(_series_radius(V)) < 1.0
    for step in (0.0, 0.05, -0.1):
        exact = _exact_U(rho_c + step, W, X)
        np.testing.assert_allclose(_eval_basis(V, step), exact, atol=1e-8)


class TestSafeRadius:
    """The Neumann radius shrinks with ρ_c; a fixed dmax is not safe."""

    @staticmethod
    def _basis(rho_c, X, cache):
        from neighbayes.samplers.negbin_reduced._flow import (
            build_unrestricted_krylov_basis,
        )

        return build_unrestricted_krylov_basis(rho_c, 0.0, 0.0, X, cache, "rho_d", 12)

    @staticmethod
    def _problem(n=17):
        from neighbayes.samplers.negbin_reduced._flow import FlowReducedGibbsCache

        W, eye = _ring_W(n), sp.eye(n)
        Wd, Wo, Ww = (sp.kron(a, b, format="csr") for a, b in ((eye, W), (W, eye), (W, W)))  # fmt: skip
        X = np.random.default_rng(2).standard_normal((n * n, 3))
        return X, FlowReducedGibbsCache(Wd, Wo, Ww, W, n)

    def test_basis_radius_tracks_rho(self):
        """The basis reports a radius that tightens as ρ_c nears stability."""
        X, cache = self._problem()
        radii = [self._basis(r, X, cache).safe_dmax for r in (0.1, 0.5, 0.9)]
        assert radii == sorted(radii, reverse=True), radii

    @pytest.mark.parametrize("rho_c", [0.3, 0.6, 0.8, 0.9])
    def test_series_accurate_at_the_clamped_radius(self, rho_c):
        """Evaluating out to ``basis.safe_dmax`` must stay accurate for every ρ_c.

        With the unclamped 0.4 default this diverges outright for ρ_c ≥ 0.6,
        since the radius of convergence is 1 − ρ_c.
        """
        from neighbayes.samplers.negbin_reduced._core import _eval_U_from_basis

        X, cache = self._problem()
        basis = self._basis(rho_c, X, cache)

        # ``safe_dmax`` is the raw convergence radius; consumers evaluate out
        # to ``min(krylov_dmax, safe_dmax)``, so test at that effective edge.
        effective = min(0.4, basis.safe_dmax)
        exact = _exact_U(rho_c + effective, cache.Wd, X)
        approx = _eval_U_from_basis(basis, effective)
        rel = np.linalg.norm(approx - exact) / np.linalg.norm(exact)
        assert rel < 1e-2, f"rho_c={rho_c}: rel err {rel:.2e} at clamped radius"


@pytest.mark.parametrize("separable", [True, False])
def test_poisson_flow_draws_do_not_depend_on_the_series(separable, monkeypatch):
    """Direct solves and the Krylov series give the same draws at one seed.

    Each ρ's series is centered on the current values of the others.  Built
    before they move, it puts ρ_o's slice at the previous ρ_d, and the draws
    part from the direct solves' at the first sweep.
    """
    from neighbayes import dgp
    from neighbayes.models import SARPoissonFlow
    from neighbayes.samplers.negbin_reduced import _flow

    d = dgp.simulate_sar_poisson_flow(n=16, rho_d=0.4, rho_o=0.3, rho_w=-0.1, seed=3)

    def draws(degree):
        init = _flow.FlowReducedGibbsCache.__init__
        with monkeypatch.context() as m:
            m.setattr(
                _flow.FlowReducedGibbsCache,
                "__init__",
                lambda self, *a, **k: init(self, *a, **k | {"krylov_degree": degree}),
            )
            model = SARPoissonFlow(d["y_vec"], d["X"], d["G"], separable=separable)
            post = model.fit(
                draws=8, tune=4, chains=1, random_seed=1, n_jobs=1, progressbar=False
            ).posterior
        return np.stack([post[k].values[0] for k in ("rho_d", "rho_o", "rho_w")])

    np.testing.assert_allclose(draws(12), draws(0), atol=1e-4)
