"""``neighbayes.logdet``: the models' log-determinants, for use outside them."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes import logdet
from neighbayes.models import SAR
from neighbayes.tests.helpers import W_to_graph, make_rook_W

W = make_rook_W(8)
RHO = np.linspace(-0.8, 0.8, 5)
EXACT = [np.linalg.slogdet(np.eye(len(W)) - r * W)[1] for r in RHO]


@pytest.mark.parametrize(
    "method, decomp, cls",
    [
        (None, "auto", logdet.EigenvalueLogdet),
        ("eigenvalue", "auto", logdet.EigenvalueLogdet),
        ("cheb", "chol", logdet.ChebyshevLogdet),
        ("cheb", "lu", logdet.ChebyshevLogdet),
        ("aaa", "auto", logdet.RationalLogdet),
        ("spline", "auto", logdet.SplineLogdet),
        ("stochastic", "auto", logdet.ChebyshevLogdet),
    ],
)
def test_each_method_returns_its_class(method, decomp, cls):
    fit = logdet.fit_logdet(W, method, decomp, rho_min=-0.9, rho_max=0.9)
    assert type(fit) is cls and isinstance(fit, logdet.Logdet)
    np.testing.assert_allclose(
        fit.values(RHO), EXACT, atol=0.5 if method == "stochastic" else 1e-3
    )


@pytest.mark.parametrize("form", [W_to_graph, sp.csr_matrix, sp.coo_matrix, np.asarray])
def test_W_may_be_a_graph_or_a_matrix(form):
    np.testing.assert_allclose(logdet.fit_logdet(form(W)).values(RHO), EXACT)


def test_it_is_the_fit_a_model_uses():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(len(W)), rng.normal(size=len(W))])
    model = SAR(y=rng.normal(size=len(W)), X=X, W=W_to_graph(W), logdet_method="cheb")
    fit = logdet.fit_logdet(W_to_graph(W), "cheb")
    np.testing.assert_array_equal(fit.coeffs, model._logdet.coeffs)


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="logdet_method must be one of"):
        logdet.fit_logdet(W, "chol_aaa")
    with pytest.raises(ValueError, match="logdet_decomp must be one of"):
        logdet.fit_logdet(W, "aaa", "qr")
