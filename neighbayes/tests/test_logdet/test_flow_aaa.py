"""The unrestricted flow log-determinant from one AAA fit to ``log|I − μW|``.

``FlowAAALogdet`` evaluates ``log|I − ρ_d(I⊗W) − ρ_o(W⊗I) − ρ_w(W⊗W)|`` and its
gradient from the poles of that fit.  These tests hold it to the dense ``n² × n²``
determinant and to the double sum over ``W``'s eigenvalues.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial import cKDTree

from neighbayes._logdet import _flow_aaa
from neighbayes._logdet._flow_aaa import FlowAAALogdet, real_spectrum_bounds
from neighbayes.dgp.utils import rook_grid_weights

PARAMS = [
    (0.0, 0.0, 0.0),
    (0.4, 0.3, 0.1),
    (0.4, 0.3, -0.12),  # separable: ρ_w = −ρ_d ρ_o
    (-0.3, 0.5, 0.15),
    (0.6, 0.5, -0.35),  # Σ|ρ| above 1, and stable
]


def _dense(W, rd, ro, rw):
    W = sp.csr_matrix(W)
    n = W.shape[0]
    eye = sp.eye(n)
    Ms = (sp.kron(eye, W), sp.kron(W, eye), sp.kron(W, W))
    A = (sp.eye(n * n) - rd * Ms[0] - ro * Ms[1] - rw * Ms[2]).toarray()
    Ainv = np.linalg.inv(A)
    return np.linalg.slogdet(A)[1], np.array(
        [-np.sum(M.toarray().T * Ainv) for M in Ms]
    )


def _eigenvalue_sum(W, rd, ro, rw):
    lam = np.linalg.eigvals(sp.csr_matrix(W).toarray())
    li, lj = lam[:, None], lam[None, :]
    g = 1 - ro * li - rd * lj - rw * li * lj
    grad = [(-lj / g).sum(), (-li / g).sum(), (-(li * lj) / g).sum()]
    return np.log(np.abs(g)).sum(), np.real(grad)


def _nearest_neighbors(n, k):
    points = np.random.default_rng(1).uniform(size=(n, 2))
    J = cKDTree(points).query(points, k + 1)[1][:, 1:]
    return sp.csr_matrix(
        (np.full(n * k, 1 / k), (np.repeat(np.arange(n), k), J.ravel())), (n, n)
    )


def _graphs():
    n = 20
    A = sp.random(n, n, density=0.12, random_state=4, format="csr")
    A = A + sp.diags(np.ones(n - 1), 1) + sp.diags(np.ones(n - 1), -1)
    A.data[:] = 1.0
    U = ((A + A.T) > 0).astype(float)
    return {
        "undirected": sp.diags(1 / np.asarray(U.sum(1)).ravel()) @ U,
        "directed": sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A,
        "unscaled": U,
        "complete": (np.ones((n, n)) - np.eye(n)) / (n - 1),
    }


GRAPHS = _graphs()


@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize("kind", GRAPHS)
def test_matches_the_dense_determinant(kind, params):
    W = GRAPHS[kind]
    hi = real_spectrum_bounds(W)[1]
    rho = np.array(params) / [hi, hi, hi**2]  # as stable as for a row-standardized W
    value, grad = FlowAAALogdet(W)(*rho)
    v0, g0 = _dense(W, *rho)
    np.testing.assert_allclose(value, v0, atol=1e-5)
    np.testing.assert_allclose(grad, g0, rtol=1e-6, atol=1e-5 * hi**2)


@pytest.mark.parametrize("graph", ["rook", "nearest neighbors"])
@pytest.mark.parametrize(
    "params, rtol",
    [
        ((0.5, 0.44, 0.04), 1e-6),
        ((0.2, 0.2, -0.58), 1e-6),
        ((0.6, 0.3, 0.09), 1e-5),
        ((0.6, 0.3, 0.0989), 5e-3),  # within 0.0011 of singular
    ],
)
def test_near_the_edge_of_the_stable_region(graph, params, rtol):
    W = rook_grid_weights(20)[0] if graph == "rook" else _nearest_neighbors(400, 6)
    value, grad = FlowAAALogdet(W)(*params)
    v0, g0 = _eigenvalue_sum(W, *params)
    np.testing.assert_allclose(value, v0, rtol=rtol)
    np.testing.assert_allclose(grad, g0, rtol=rtol)


@pytest.mark.parametrize("kind", ["undirected", "directed"])
def test_the_gradient_is_the_value_s_own(kind):
    """MALA and NUTS need the two to agree, whatever the fit's error."""
    logdet, rho, h = FlowAAALogdet(GRAPHS[kind]), np.array([0.5, 0.3, -0.2]), 1e-5
    steps = h * np.eye(3)
    slopes = [(logdet(*(rho + e))[0] - logdet(*(rho - e))[0]) / (2 * h) for e in steps]
    np.testing.assert_allclose(logdet(*rho)[1], slopes, rtol=1e-6)


@pytest.mark.parametrize("kind", ["undirected", "directed"])
def test_unstable_parameters_raise(kind):
    with pytest.raises(ValueError, match="stability"):
        FlowAAALogdet(GRAPHS[kind])(0.6, 0.5, 0.0)


def test_a_nilpotent_w_has_determinant_one():
    W = sp.diags(np.ones(29), 1, shape=(30, 30))
    value, grad = FlowAAALogdet(W)(0.4, 0.3, 0.1)
    assert value == 0.0
    np.testing.assert_array_equal(grad, 0.0)


def test_cholesky_and_lu_agree_and_auto_picks_by_symmetry():
    W, rho = GRAPHS["undirected"], (0.4, 0.3, 0.1)
    auto, chol, lu = (FlowAAALogdet(W, d)(*rho)[0] for d in ("auto", "chol", "lu"))
    assert auto == chol
    np.testing.assert_allclose(chol, lu, atol=1e-6)
    with pytest.raises(ValueError, match="symmetriz"):
        FlowAAALogdet(GRAPHS["directed"], "chol")


def test_the_cost_is_a_fixed_number_of_factorizations(monkeypatch):
    calls = []

    class Counted(_flow_aaa.CholAAAContext):
        def logdet_at(self, rho):
            calls.append(rho)
            return super().logdet_at(rho)

    monkeypatch.setattr(_flow_aaa, "CholAAAContext", Counted)
    logdet = FlowAAALogdet(rook_grid_weights(20)[0])
    for params in PARAMS:
        logdet(*params)
    assert len(calls) == _flow_aaa.N_NODES


def test_two_fits_to_one_w_are_identical():
    """A chain's draws depend on its seed alone."""
    W = _nearest_neighbors(400, 6)
    a, b = (FlowAAALogdet(W)(0.4, 0.3, 0.1) for _ in range(2))
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
