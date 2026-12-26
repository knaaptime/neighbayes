"""The solvers for ``I − ρW``: which one a ``W`` gets, and that it is right.

``_DSymCholSolver`` runs Cholesky on the symmetric matrix similar to ``I − ρW``,
for every row-standardized undirected graph; ``KluSarSolver`` runs LU on
``I − ρW`` itself, for directed ``W``.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes import _sparse_lu as sparse_lu
from neighbayes._sparse_lu import CachedSparseSolver, solve_sparse
from neighbayes.samplers._utils._sparse_solve import (
    KluSarSolver,
    _DSymCholSolver,
    _symmetrizing_diagonal,
    make_sar_solver,
)


def _row_standardize(W):
    W = sp.csr_matrix(W)
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return (sp.diags(1.0 / deg) @ W).tocsc()


def _ring(n=200):
    return _row_standardize(
        sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr")
    )


def _queen(side=12):
    path = sp.diags([np.ones(side - 1), np.ones(side), np.ones(side - 1)], [-1, 0, 1])
    return _row_standardize(sp.kron(path, path) - sp.identity(side * side))


def _directed(n=300, k=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n), k)
    cols = (rows + rng.integers(1, 40, size=rows.size)) % n
    W = sp.coo_matrix((rng.random(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    return _row_standardize(W)


def test_the_route_is_symmetrizability_not_symmetry():
    """Row-standardizing breaks ``W == Wᵀ`` but keeps a symmetrizing diagonal."""
    for W in (_ring(), _queen()):
        assert (abs(W - W.T) > 1e-12).nnz > 0
        assert _symmetrizing_diagonal(W) is not None
        assert isinstance(make_sar_solver(W), _DSymCholSolver)
    assert _symmetrizing_diagonal(_directed()) is None
    assert isinstance(make_sar_solver(_directed()), KluSarSolver)


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7, -0.4])
@pytest.mark.parametrize("builder", [_ring, _queen, _directed])
def test_solve_and_logdet_match_dense(builder, rho):
    W = builder()
    n = W.shape[0]
    A = np.eye(n) - rho * W.toarray()
    B = np.random.default_rng(5).standard_normal((n, 3))
    solvers = [KluSarSolver(W)]
    if builder is not _directed:
        solvers.append(make_sar_solver(W))
    for solver in solvers:
        solver.factorize(0.5)  # a later factorization must replace this one
        solver.factorize(rho)
        x = solver.solve(B)
        assert np.abs(A @ x - B).max() < 1e-9
        np.testing.assert_allclose(solver.solve(B[:, 0]), x[:, 0])
        assert abs(solver.logdet() - np.linalg.slogdet(A)[1]) < 1e-9


@pytest.fixture(params=["klu", "umfpack"])
def backend(request, monkeypatch):
    monkeypatch.setenv("NEIGHBAYES_SPARSE_BACKEND", request.param)
    return request.param


def test_columns_of_the_inverse_match_dense(backend):
    """KLU and UMFPACK scale the rows of ``A`` in different orders."""
    W = _directed(60)
    W = sp.diags(np.linspace(0.1, 3.0, 60)) @ W  # rows on different scales
    T = CachedSparseSolver([W], 60).triangles([-0.4])
    inverse = np.linalg.inv(np.eye(60) - 0.4 * W.toarray())
    np.testing.assert_allclose(T.inverse_columns(0, 60), inverse, atol=1e-11)
    np.testing.assert_allclose(T.inverse_columns(7, 20), inverse[:, 7:20], atol=1e-11)


def test_solve_sparse_takes_any_matrix_and_a_read_only_rhs(backend):
    """scikit-sparse takes no read-only buffer, and JAX callbacks pass nothing else."""
    rng = np.random.default_rng(0)
    patterns = [sp.random(30, 30, density=0.15, random_state=k) for k in (1, 2)]
    for rhs in (rng.normal(size=30), rng.normal(size=(30, 3))):
        rhs.flags.writeable = False
        for scale in (1.0, 0.5):  # the second round reuses each pattern's analysis
            for P in patterns:
                A = scale * P + 4 * sp.identity(30)
                np.testing.assert_allclose(A @ solve_sparse(A, rhs), rhs, atol=1e-10)


def test_an_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("NEIGHBAYES_SPARSE_BACKEND", "scipy")
    with pytest.raises(ValueError, match="NEIGHBAYES_SPARSE_BACKEND"):
        CachedSparseSolver([_ring(6)], 6).solve([-0.3], np.ones(6))


@pytest.mark.parametrize("shape", [(300,), (300, 4), (300, 300)])
def test_transposed_solves_share_the_factorization(monkeypatch, backend, shape):
    """KLU takes the right-hand sides of a transposed solve as rows, so a square
    one passed the wrong way round would not raise."""
    W = _directed()
    A = np.eye(300) - 0.6 * W.toarray()
    b = np.random.default_rng(3).standard_normal(shape)
    lu = CachedSparseSolver([W], 300)
    np.testing.assert_allclose(lu.solve([-0.6], b), np.linalg.solve(A, b))
    monkeypatch.setattr(sparse_lu, "_refactor", None)  # a second one would raise
    x = lu.solve([-0.6], b, transpose=True)
    np.testing.assert_allclose(x, np.linalg.solve(A.T, b))


@pytest.mark.filterwarnings("ignore::Warning")
def test_a_singular_matrix_raises(backend):
    solver = CachedSparseSolver([_ring(6)], 6)
    b = np.ones(6)
    before = solver.solve([-0.3], b)
    with pytest.raises(np.linalg.LinAlgError):
        solver.solve([-1.0], b)
    with pytest.raises(RuntimeError, match="factorize"):
        solver.solve_factored(b)
    np.testing.assert_array_equal(solver.solve([-0.3], b), before)


def test_a_solver_pickles_without_its_factor():
    W = _directed(50)
    solver = CachedSparseSolver([W], 50)
    b = np.arange(50.0)
    x = solver.solve([-0.4], b)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(solver)).solve([-0.4], b), x
    )


NUMPY_ONLY = """
import sys
from neighbayes import dgp, models

runs = [
    ("SAR", dgp.simulate_sar, {}),
    ("SARLogit", dgp.simulate_sar_logit, {}),
    ("SARNegBin", dgp.simulate_sar_negbin, {}),
    ("SARZINB", dgp.simulate_sar_zinb, {}),
    ("SARNegBin", dgp.simulate_sar_negbin, {"T": 2}),
    ("NegBin", dgp.simulate_negbin, {"T": 2}),
]
for name, simulate, design in runs:
    d = simulate(n_side=6, seed=1, **design)
    model = getattr(models, name)(
        y=d["y"], X=d["X"], W=d["W_sparse"], N=36 if design else None, **design
    )
    model.fit(draws=20, tune=20, chains=1, backend="numpy", progressbar=False)
    model.impacts()
    # Not "jax": arviz puts an unloaded lazy module of that name in sys.modules.
    loaded = {"jaxlib", "sparsax"} & sys.modules.keys()
    if loaded:
        sys.exit(f"{name} {design} loaded {sorted(loaded)}")
"""


def test_the_numpy_path_does_not_import_jax():
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", NUMPY_ONLY],
        capture_output=True,
        text=True,
        env={**os.environ, "EAGER_IMPORT": ""},
    )
    assert done.returncode == 0, done.stderr[-2000:]
