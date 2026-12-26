"""Every form of ``log|I − ρW|``, on every backend, against the exact determinant.

:func:`fit_key` returns one of four classes.  Each evaluates its arrays as a
float, over an array of draws, as a gradient, in PyTensor and in JAX; the tests
here hold all five to the exact value, or to each other, for every method.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes._logdet import _fit, fit_key, jax_evaluator
from neighbayes._logdet._representations import (
    ChebyshevLogdet,
    EigenvalueLogdet,
    RationalLogdet,
)
from neighbayes.tests.helpers import make_rook_W

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="JAX not installed"
)

LO, HI = -0.9, 0.9
RHO = np.linspace(-0.85, 0.85, 9)

#: Each method's largest error in the value and in the gradient on ``RHO``.
TOLERANCE = {
    "eigenvalue": (1e-11, 1e-10),
    "chol_cheb": (1e-7, 1e-6),
    "lu_cheb": (1e-7, 1e-6),
    "chol_aaa": (1e-5, 5e-3),
    "lu_aaa": (1e-5, 5e-3),
    "lu_spline": (5e-5, 1e-2),
    # Fifty probes, not a fit to exact values.
    "stoch_cheb": (0.2, 2.0),
}
SYMBOLIC = [m for m in TOLERANCE if m != "lu_spline"]


def _knn(n: int = 81, k: int = 4) -> np.ndarray:
    """Row-standardized directed k-nearest-neighbor weights: complex eigenvalues."""
    xy = np.random.default_rng(0).uniform(size=(n, 2))
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    W = np.zeros((n, n))
    np.put_along_axis(W, np.argsort(d, axis=1)[:, :k], 1.0 / k, axis=1)
    return W


WEIGHTS = {"rook": make_rook_W(9), "knn": _knn()}
CASES = [
    (graph, method)
    for graph in WEIGHTS
    for method in TOLERANCE
    # Cholesky needs a symmetric W.
    if graph == "rook" or not method.startswith("chol")
]


@pytest.fixture(params=CASES, ids="-".join)
def case(request):
    graph, method = request.param
    W = WEIGHTS[graph]
    return W, method, fit_key(W, method, LO, HI)


def _exact(W, rho):
    return np.linalg.slogdet(np.eye(len(W)) - rho * W)[1]


def _exact_gradient(W, rho):
    return -np.trace(W @ np.linalg.inv(np.eye(len(W)) - rho * W))


def test_the_directed_weights_have_a_complex_spectrum():
    assert np.abs(np.linalg.eigvals(WEIGHTS["knn"]).imag).max() > 0.1


def test_values_and_gradient_match_the_exact_ones(case):
    W, method, logdet = case
    tol, grad_tol = TOLERANCE[method]
    exact = [_exact(W, r) for r in RHO]
    np.testing.assert_allclose(logdet.values(RHO), exact, rtol=0, atol=tol)
    np.testing.assert_allclose([logdet.value(r) for r in RHO], logdet.values(RHO))
    np.testing.assert_allclose(
        logdet.gradient(RHO), [_exact_gradient(W, r) for r in RHO], atol=grad_tol
    )


def test_gradient_is_the_derivative_of_the_value(case):
    """Leapfrog and the LM tests need the pair to agree, whatever the fit's error."""
    _, _, logdet = case
    h = 1e-5
    slope = (logdet.values(RHO + h) - logdet.values(RHO - h)) / (2 * h)
    np.testing.assert_allclose(logdet.gradient(RHO), slope, rtol=1e-5, atol=1e-5)


@requires_jax
def test_jax_matches_numpy(case):
    import jax

    _, _, logdet = case
    evaluate, params = jax_evaluator(logdet.kind, 3), logdet.jax_params()
    assert all(a.dtype == np.float64 for a in params)
    value = jax.jit(jax.vmap(evaluate, (0, None)))(RHO, params)
    slope = jax.jit(jax.vmap(jax.grad(evaluate), (0, None)))(RHO, params)
    np.testing.assert_allclose(value, 3 * logdet.values(RHO), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(slope, 3 * logdet.gradient(RHO), rtol=1e-7, atol=1e-8)


@requires_jax
@pytest.mark.parametrize("method", ["chol_cheb", "chol_aaa"])
def test_padded_parameters_evaluate_to_the_same_value(method):
    """A refit with fewer terms must slot into a compiled sweep unchanged."""
    logdet = fit_key(WEIGHTS["rook"], method, LO, HI)
    evaluate = jax_evaluator(logdet.kind)
    padded = logdet.jax_params(capacity=logdet.order + 40)
    assert len(padded[0]) == logdet.order + 40
    for rho in RHO:
        assert float(evaluate(rho, padded)) == pytest.approx(
            logdet.value(rho), abs=1e-10
        )
    with pytest.raises(ValueError, match="capacity"):
        logdet.jax_params(capacity=2)


@pytest.mark.parametrize("graph, method", [c for c in CASES if c[1] in SYMBOLIC])
def test_pytensor_matches_numpy(graph, method):
    """Compiling the Chebyshev series unrolled took over 100 s at 50 terms."""
    import pytensor
    import pytensor.tensor as pt

    logdet = fit_key(WEIGHTS[graph], method, LO, HI, T=2)
    rho = pt.dscalar("rho")
    term = logdet.symbolic(rho)
    f = pytensor.function([rho], [term, pytensor.grad(term, rho)])
    value, slope = np.array([f(r) for r in RHO]).T
    np.testing.assert_allclose(value, logdet.values(RHO), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(slope, logdet.gradient(RHO), rtol=1e-7, atol=1e-8)


def test_the_spline_has_no_pytensor_form():
    with pytest.raises(ValueError, match="no PyTensor form"):
        fit_key(WEIGHTS["rook"], "lu_spline", LO, HI).symbolic(0.1)


def test_T_multiplies_the_value_and_the_gradient(case):
    _, _, logdet = case
    panel = logdet.repeated(6)
    np.testing.assert_allclose(panel.values(RHO), 6 * logdet.values(RHO))
    np.testing.assert_allclose(panel.gradient(RHO), 6 * logdet.gradient(RHO))
    assert panel.value(0.3) == pytest.approx(6 * logdet.value(0.3))


def test_a_kronecker_filter_is_two_evaluations():
    """``log|L_o ⊗ L_d| = n log|I − ρ_d W| + n log|I − ρ_o W|``, the separable flows'."""
    W, (d, o) = make_rook_W(3), (0.4, -0.2)
    n = len(W)
    logdet = fit_key(W, "eigenvalue", T=n)
    filters = np.kron(np.eye(n) - o * W, np.eye(n) - d * W)
    exact = np.linalg.slogdet(filters)[1]
    assert logdet.value(d) + logdet.value(o) == pytest.approx(exact)


def test_the_rational_form_is_finite_at_its_support_points():
    """Both barycentric sums divide by zero there; the limits are exact."""
    W = WEIGHTS["rook"]
    logdet = fit_key(W, "chol_aaa", LO, HI)
    assert isinstance(logdet, RationalLogdet)
    at = logdet.support_points
    np.testing.assert_array_equal(logdet.values(at), logdet.support_values)
    np.testing.assert_array_equal([logdet.value(z) for z in at], logdet.support_values)
    beside = 0.5 * (logdet.gradient(at + 1e-7) + logdet.gradient(at - 1e-7))
    np.testing.assert_allclose(logdet.gradient(at), beside, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("coeffs", [[2.5], [2.5, 1.5]])
def test_short_chebyshev_series(coeffs):
    logdet = ChebyshevLogdet(np.array(coeffs), -0.5, 0.9)
    reference = np.polynomial.Chebyshev(coeffs, domain=[-0.5, 0.9])
    rho = np.array([-0.2, 0.7])
    np.testing.assert_allclose(logdet.values(rho), reference(rho))
    np.testing.assert_allclose(logdet.gradient(rho), reference.deriv()(rho))


def test_no_draws_give_no_values(case):
    _, _, logdet = case
    assert logdet.values(np.array([])).shape == (0,)
    assert logdet.gradient(np.array([])).shape == (0,)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown logdet method"):
        fit_key(WEIGHTS["rook"], "trace_series")


class TestFitsAreKept:
    """Models on one W ask for the same fit, and each costs factorizations."""

    @pytest.fixture
    def fits(self, monkeypatch):
        """The methods fitted since the test began, from an empty cache."""
        monkeypatch.setattr(_fit, "_FITS", type(_fit._FITS)())
        made = []

        def counted(method, fit):
            def wrapper(*args, **kwargs):
                made.append(method)
                return fit(*args, **kwargs)

            return wrapper

        monkeypatch.setattr(
            _fit, "_FITTERS", {m: counted(m, f) for m, f in _fit._FITTERS.items()}
        )
        return made

    def test_one_fit_per_W_method_and_interval(self, fits):
        W = sp.csr_matrix(WEIGHTS["rook"])
        fit_key(W, "chol_aaa", LO, HI)
        fit_key(W.copy(), "chol_aaa", LO, HI, T=4)
        assert fits == ["chol_aaa"]
        fit_key(W, "chol_aaa", 0.0, HI)
        fit_key(0.5 * W, "chol_aaa", 0.0, HI)
        assert len(fits) == 3

    def test_the_oldest_fit_goes_first(self, fits, monkeypatch):
        monkeypatch.setattr(_fit, "_MAX_FITS", 2)
        W = WEIGHTS["rook"]
        for hi in (0.7, 0.8, 0.7, 0.9, 0.7, 0.8):
            fit_key(W, "chol_aaa", LO, hi)
        # 0.7 was used last when 0.9 arrived, so 0.8 made way.
        assert len(fits) == 4 and len(_fit._FITS) == 2

    @pytest.mark.parametrize(
        "backend", ["numpy"] if sys.platform.startswith("win") else ["numpy", "jax"]
    )
    def test_a_model_fits_its_logdet_once(self, fits, backend):
        from neighbayes.models import SAR

        W = WEIGHTS["rook"]
        rng = np.random.default_rng(0)
        X = np.column_stack([np.ones(len(W)), rng.normal(size=len(W))])
        model = SAR(
            y=X.sum(axis=1) + rng.normal(size=len(W)),
            X=X,
            W=sp.csr_matrix(W),
            logdet_method="stochastic",
            logdet_adapt=False,
        )
        kw = dict(draws=50, tune=50, chains=2, random_seed=1, progressbar=False)
        model.fit(**kw, backend=backend)
        assert fits == ["stoch_cheb"]


def test_eigenvalues_are_kept_complex():
    """Narrowed to reals, a directed W's log-determinant is biased."""
    W = WEIGHTS["knn"]
    logdet = fit_key(W, "eigenvalue")
    assert isinstance(logdet, EigenvalueLogdet)
    real_only = EigenvalueLogdet(logdet.eigs.real)
    assert abs(logdet.value(0.9) - _exact(W, 0.9)) < 1e-10
    assert abs(real_only.value(0.9) - _exact(W, 0.9)) > 0.01
