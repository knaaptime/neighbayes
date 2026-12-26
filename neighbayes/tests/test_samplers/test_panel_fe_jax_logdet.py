"""A panel's JAX Jacobian is ``T·log|I_N − ρW|``, with ``T`` counted once.

Counting it twice gave ``T²·log|I_N − ρW|``, which pulled ρ toward zero, the
more so the longer the panel.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes._logdet import jax_evaluator
from neighbayes.models import SAR
from neighbayes.tests.helpers import W_to_graph, make_rook_W

pytest.importorskip("jax")


@pytest.mark.parametrize("method", ["cheb", "eigenvalue"])
def test_panel_jacobian_counts_T_once(method):
    N, T = 16, 6
    W = make_rook_W(4)
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(N * T), rng.standard_normal(N * T)])
    model = SAR(
        y=rng.standard_normal(N * T),
        X=X,
        W=W_to_graph(W),
        N=N,
        T=T,
        logdet_method=method,
    )
    logdet = model._jacobian_logdet
    evaluate, params = jax_evaluator(logdet.kind, logdet.T), logdet.jax_params()
    for rho in (0.2, 0.5, 0.8):
        exact = np.linalg.slogdet(np.eye(N) - rho * W)[1]
        np.testing.assert_allclose(evaluate(rho, params), T * exact, rtol=1e-4)
