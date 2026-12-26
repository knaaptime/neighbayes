"""The flow filters of the count samplers: ``(I_T ⊗ A(ρ))⁻¹X`` against dense solves.

A wrong solve does not raise.  It distorts ρ's conditional, which has shown up
only as slow mixing and a biased ρ_o, or as posterior correlations too weak.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes import dgp
from neighbayes.models import SARNegBinFlow, SARPoissonFlow
from neighbayes.samplers.flow import _filters
from neighbayes.samplers.flow._filters import (
    FlowSeparableFilter,
    FlowUnrestrictedFilter,
    spectrum_corners,
    stable_interval,
)

N, K = 5, 3
RHO = {"rho_d": 0.4, "rho_o": 0.2, "rho_w": 0.1}


def _weights(n=N, seed=0):
    """An asymmetric row-standardized ``W``, so an exchanged axis shows."""
    rng = np.random.default_rng(seed)
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.6) + 1e-3
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W / W.sum(axis=1, keepdims=True))


def _flow_weights(W):
    """``(W_d, W_o, W_w)``, a flow's row being its origin."""
    eye = sp.eye(W.shape[0])
    return [sp.kron(a, b, format="csr") for a, b in ((eye, W), (W, eye), (W, W))]


def _filter(kind, W, T, positive=False):
    if kind == "separable":
        return FlowSeparableFilter(W, T, -0.999, 0.999)
    return FlowUnrestrictedFilter(*_flow_weights(W), W, T, -0.999, 0.999, positive)


def _dense(filt, W, rho, X):
    """``A(ρ)⁻¹`` applied to each period of ``X``."""
    r = filt.named(rho)
    A = np.eye(W.shape[0] ** 2)
    for name, W_k in zip(RHO, _flow_weights(W), strict=True):
        A = A - r[name] * W_k.toarray()
    return np.concatenate([np.linalg.solve(A, x) for x in np.split(X, filt.T)])


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("kind", ["separable", "unrestricted"])
def test_solves_match_dense(kind, T):
    """``solve``, and ``path`` along each ρ, near its start and far from it."""
    W = _weights()
    filt = _filter(kind, W, T)
    X = np.random.default_rng(1).standard_normal((T * N * N, K))
    rho = {name: RHO[name] for name in filt.names}
    np.testing.assert_allclose(filt.solve(rho, X), _dense(filt, W, rho, X), atol=1e-10)
    for name in filt.names:
        at = filt.path(rho, name, X)
        for v in (rho[name], rho[name] + 0.02, -0.3, 0.55 - rho[name]):
            exact = _dense(filt, W, rho | {name: v}, X)
            np.testing.assert_allclose(at(v), exact, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            at(rho[name] + 0.02),
            _dense(filt, W, rho | {name: rho[name] + 0.02}, X),
            atol=1e-9,
        )


@pytest.mark.parametrize("rho_d", [0.3, 0.6, 0.8, 0.9])
def test_the_series_is_accurate_out_to_its_radius(rho_d, monkeypatch):
    """The radius of convergence is ``1 − ρ_d`` here, below the largest step for
    ``ρ_d ≥ 0.6``: a fixed step diverges."""
    n = 17
    ring = sp.diags([1.0, 1.0, 1.0, 1.0], [1, -1, n - 1, 1 - n], shape=(n, n)) / 2
    W = sp.csr_matrix(ring)
    filt = _filter("unrestricted", W, 1)
    X = np.random.default_rng(2).standard_normal((n * n, K))
    rho = {"rho_d": rho_d, "rho_o": 0.0, "rho_w": 0.0}
    radii = []
    radius = _filters._series_radius
    monkeypatch.setattr(
        _filters, "_series_radius", lambda V: radii.append(radius(V)) or radii[-1]
    )
    at = filt.path(rho, "rho_d", X)
    assert 0.0 < radii[0] < 1.0 - rho_d
    v = rho_d + min(0.4, radii[0])
    exact = filt.solve(rho | {"rho_d": v}, X)
    assert np.linalg.norm(at(v) - exact) < 1e-2 * np.linalg.norm(exact)


@pytest.mark.requires_jax
def test_the_jax_series_matches_a_direct_solve():
    """The JAX sweep's basis and its Horner evaluation, against ``(I − ρW)⁻¹X``."""
    pytest.importorskip("jax")
    import jax.numpy as jnp

    from neighbayes._jax_dispatch import ensure_x64
    from neighbayes.samplers._utils._sparsax_lu import bind_sar_solve, sar_lu
    from neighbayes.samplers.flow._negbin_unrestricted_jax import (
        _eval_basis,
        _krylov_basis,
        _series_radius,
    )

    ensure_x64()
    W, rho_c = _weights(60), 0.3
    X = np.random.default_rng(3).standard_normal((60, K))
    solve = bind_sar_solve(*sar_lu(W))
    V = _krylov_basis(
        lambda rhs: solve(rho_c, rhs), jnp.asarray(X), jnp.asarray(W.toarray()), 12
    )
    assert V.shape == (13, 60, K)
    np.testing.assert_allclose(_series_radius(V), _filters._series_radius(list(V)))
    for step in (0.0, 0.05, -0.1):
        exact = np.linalg.solve(np.eye(60) - (rho_c + step) * W.toarray(), X)
        np.testing.assert_allclose(_eval_basis(V, step), exact, atol=1e-8)


@pytest.mark.parametrize(
    "model, backend",
    [
        (SARPoissonFlow, "numpy"),
        (SARNegBinFlow, "numpy"),
        pytest.param(SARNegBinFlow, "jax", marks=pytest.mark.requires_jax),
    ],
)
def test_draws_do_not_depend_on_the_series(model, backend, monkeypatch):
    """Direct solves and the series give the same draws at one seed.

    Each ρ's series is centered on the current values of the others.  Built
    before they move, it puts ρ_o's slice at the previous ρ_d, and the draws
    part from the direct solves' at the first sweep.
    """
    modules = [_filters]
    if backend == "jax":
        from neighbayes.samplers.flow import _negbin_unrestricted_jax

        # The sweep is compiled again, with the step it is given here.
        monkeypatch.setattr(
            _negbin_unrestricted_jax, "cached_sweep", lambda key, build: build()
        )
        modules.append(_negbin_unrestricted_jax)
    d = dgp.simulate_sar_poisson_flow(n=16, rho_d=0.4, rho_o=0.3, rho_w=-0.1, seed=3)

    def draws(max_step):
        with monkeypatch.context() as m:
            for module in modules:
                m.setattr(module, "SERIES_MAX_STEP", max_step)
            post = (
                model(d["y_vec"], d["X"], d["G"])
                .fit(
                    draws=8, tune=4, chains=1, random_seed=1, progressbar=False,
                    backend=backend, **({"n_jobs": 1}),
                )
                .posterior
            )  # fmt: skip
        return np.stack([post[k].values[0] for k in RHO])

    np.testing.assert_allclose(draws(0.4), draws(0.0), atol=1e-4)


def _stable(rho, corners):
    """Whether each ρ is inside its interval given the other two."""
    ends = [stable_interval(np.asarray(rho), k, corners) for k in range(3)]
    inside = {bool(lo < v < hi) for v, (lo, hi) in zip(rho, ends, strict=True)}
    assert len(inside) == 1  # one region, whichever ρ is asked about
    return inside.pop()


class TestStableRegion:
    """The unrestricted system's spectrum, from the corners of ``W``'s."""

    @pytest.mark.parametrize(
        "rho,expected",
        [
            ((0.35, 0.25, 0.10), True),
            # The profile MLE of a synthetic data set, least eigenvalue 0.244.
            ((0.487, 0.391, -0.122), True),
            ((0.5, 0.4, -0.2), True),
            ((0.7, 0.6, -0.4), True),
            ((0.8, 0.7, -0.5), False),
            ((0.9, 0.9, -0.8), False),
            ((0.45, 0.45, 0.30), False),
        ],
    )
    def test_known_points(self, rho, expected):
        ends = (-0.529, 1.0)
        corners = np.array([(b, a, a * b) for a in ends for b in ends])
        assert _stable(rho, corners) is expected

    @pytest.mark.parametrize("standardized", [True, False])
    def test_matches_the_true_spectrum(self, standardized):
        W = sp.csr_matrix(dgp.simulate_sar_poisson_flow(n=9, seed=3)["W"])
        if not standardized:
            W = (W > 0).astype(np.float64)
        corners, lags = spectrum_corners(W), [w.toarray() for w in _flow_weights(W)]
        rng = np.random.default_rng(0)
        seen = set()
        for _ in range(40):
            rho = rng.uniform(-0.6, 0.6, 3) / corners.max(axis=0)
            A = np.eye(81) - sum(r * w for r, w in zip(rho, lags, strict=True))
            stable = bool(np.linalg.eigvals(A).real.min() > _filters.STABILITY_MARGIN)
            assert _stable(rho, corners) is stable, rho
            seen.add(stable)
        assert seen == {True, False}

    @pytest.fixture(scope="class")
    def binary_model(self):
        """A flow under weights whose largest eigenvalue is near 3, not 1."""
        d = dgp.simulate_sar_poisson_flow(n=9, rho_d=0.4, rho_o=0.3, rho_w=-0.1, seed=3)
        W = (sp.csr_matrix(d["W"]) > 0).astype(np.float64)
        return SARNegBinFlow(d["y_vec"], d["X"], W, nonnegative_dependence=False)

    @pytest.mark.parametrize(
        "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
    )
    def test_draws_stay_in_it(self, binary_model, backend):
        post = binary_model.fit(
            draws=100, tune=50, chains=2, random_seed=1, progressbar=False,
            backend=backend,
        ).posterior  # fmt: skip
        rho = np.stack([post[k].values.ravel() for k in RHO])
        least = (1.0 - spectrum_corners(binary_model._W_sparse) @ rho).min(axis=0)
        assert least.min() > _filters.STABILITY_MARGIN

    def test_the_pymc_model_has_the_same_region(self, binary_model):
        model = binary_model._build_pymc_model()
        rho = [model[k] for k in RHO]
        wall = model.compile_fn(
            model["stability"], inputs=rho, on_unused_input="ignore", point_fn=False
        )
        corners = spectrum_corners(binary_model._W_sparse)
        points = np.random.default_rng(1).uniform(-0.4, 0.4, (40, 3))
        stable = [_stable(point, corners) for point in points]
        assert [float(wall(*point)) == 0.0 for point in points] == stable
        assert len(set(stable)) == 2


def test_a_start_is_stable_under_large_weights():
    W = sp.csr_matrix(10.0 * _weights())
    filt = _filter("unrestricted", W, 1)
    for seed in range(20):
        start = filt.init(np.random.default_rng(seed))
        assert _stable(list(start.values()), filt.corners)


@pytest.mark.parametrize("model", [SARNegBinFlow, SARPoissonFlow])
@pytest.mark.parametrize("separable", [True, False])
def test_an_unknown_fit_keyword_raises(model, separable):
    d = dgp.simulate_sar_poisson_flow(n=5, seed=3)
    m = model(d["y_vec"], d["X"], d["G"], separable=separable)
    with pytest.raises(TypeError, match="Unexpected keyword arguments.*slice_width"):
        m.fit(draws=2, tune=2, chains=1, backend="numpy", slice_width=0.1)
