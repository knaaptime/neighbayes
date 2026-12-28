"""The LeSage effects of the flow models: :mod:`neighbayes.models.flow._effects`.

``FlowEffectSums`` averages the responses to a shock over the ``n² × n²`` inverse of
the flow filter without forming it.  These tests hold it to that inverse, at every
kind of stable draw.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes.dgp import simulate_sar_flow
from neighbayes.dgp.utils import rook_grid_weights
from neighbayes.models.flow import SARFlow
from neighbayes.models.flow._effects import (
    EFFECT_KEYS,
    FlowEffectSums,
    aspatial_sums,
    flow_effects,
)


def _reference_masks(n):
    """Dense boolean LeSage masks (N, n) — test-only reference."""
    N = n * n
    flat = np.arange(N)
    o_idx, d_idx = np.divmod(flat, n)
    j = np.arange(n)
    dmask = (d_idx[:, None] == j) & (o_idx[:, None] != j)
    omask = (o_idx[:, None] == j) & (d_idx[:, None] != j)
    imask = (o_idx[:, None] == j) & (d_idx[:, None] == j)
    return dmask, omask, imask


def _dense_sums(W, rd, ro, rw):
    """The masked response sums by solves with the ``n² × n²`` filter."""
    W = sp.csr_matrix(W)
    n = W.shape[0]
    eye = sp.eye(n)
    A = sp.eye(n * n) - rd * sp.kron(eye, W) - ro * sp.kron(W, eye) - rw * sp.kron(W, W)
    lu = sp.linalg.splu(sp.csc_matrix(A))
    dmask, omask, imask = _reference_masks(n)
    out = []
    for shock in (dmask | imask, omask | imask, imask):
        T = lu.solve(shock.astype(float))
        out.append([T.sum(), T[imask].sum(), T[omask].sum(), T[dmask].sum()])
    return np.array(out) / n**2


def _row_standardized(A):
    A = sp.csr_matrix(A, dtype=np.float64)
    return sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)) @ A


def _links(n, k, seed=0):
    """``k`` directed links from each of ``n`` units, at random."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, rng.choice(np.delete(np.arange(n), i), k, replace=False)] = 1.0
    return A


def _isolates(n):
    A = _links(n, 3)
    A[:2] = A[:, :2] = 0.0
    return A


def _chain_into_a_pair(n):
    A = np.eye(n, k=1)
    A[-1, -2] = 1.0
    return A


WEIGHTS = {
    "undirected": lambda: rook_grid_weights(5)[0],
    "directed": lambda: _row_standardized(_links(24, 4)),
    "isolates": lambda: _row_standardized(_isolates(20)),
    "not standardized": lambda: 0.4 * (_links(20, 2) + _links(20, 2).T),
    # Hard to fit: poles on the circle, repeated zero eigenvalues, long chains.
    "directed ring": lambda: np.roll(np.eye(24), 1, axis=1),
    "one link each": lambda: _row_standardized(_links(24, 1)),
    "chain into a pair": lambda: _chain_into_a_pair(24),
    "no cycles": lambda: np.eye(20, k=1),
}

#: Multiples of ``1/λ_max``, and of its square for ``ρ_w``.
DRAWS = [
    (0.0, 0.0, 0.0),
    (0.4, 0.3, 0.1),
    (0.4, 0.3, -0.12),  # separable
    (-0.3, 0.5, 0.15),
    (0.6, 0.5, -0.35),  # Σ|ρ| above 1, and stable
    (0.9, 0.8, -0.75),
    (0.5, 0.3, 0.199),  # 0.001 from the edge
    (0.9876, 0.9988, -0.9876 * 0.9988),
]


@pytest.mark.parametrize("kind", WEIGHTS)
def test_sums_match_the_dense_inverse(kind):
    W = sp.csr_matrix(WEIGHTS[kind]())
    sums = FlowEffectSums(W)
    top = 1.0 / sums.hi
    draws = np.array(DRAWS) * [top, top, top**2]
    got = sums(*draws.T)
    assert got.shape == (len(DRAWS), 3, 4)
    for value, rho in zip(got, draws, strict=True):
        ref = _dense_sums(W, *rho)
        np.testing.assert_allclose(value, ref, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("kind", ["undirected", "directed", "one link each"])
def test_separable_sums_match_the_dense_inverse(kind):
    W = sp.csr_matrix(WEIGHTS[kind]())
    sums = FlowEffectSums(W, separable=True)
    d, o = np.array([0.4, -0.7, 0.9995, 0.999]), np.array([0.3, 0.9, 0.4, 0.999])
    for value, rho in zip(
        sums(d, o, -d * o), zip(d, o, -d * o, strict=True), strict=True
    ):
        ref = _dense_sums(W, *rho)
        np.testing.assert_allclose(value, ref, atol=1e-6 * np.abs(ref).max())


def test_an_unstable_draw_is_refused():
    sums = FlowEffectSums(rook_grid_weights(4)[0])
    with pytest.raises(ValueError, match="not stable at \\(0.7000, 0.6000, 0.1000"):
        sums([0.2, 0.7], [0.1, 0.6], [0.0, 0.1])


def test_draws_are_evaluated_in_blocks():
    sums = FlowEffectSums(rook_grid_weights(4)[0])
    rng = np.random.default_rng(0)
    d, o, w = rng.uniform(0.0, 0.3, (3, 2 * sums._BLOCK + 5))
    got = sums(d, o, w)
    for i in (0, sums._BLOCK, d.size - 1):
        np.testing.assert_allclose(got[i], sums(d[i], o[i], w[i])[0], rtol=1e-12)


def test_aspatial_sums_are_the_sums_at_zero():
    W = rook_grid_weights(3)[0]
    np.testing.assert_allclose(
        aspatial_sums(9), FlowEffectSums(W)(0.0, 0.0, 0.0), atol=1e-7
    )


def test_effects_of_an_aspatial_mean():
    """With ``A = I`` the effects are Thomas-Agnan and LeSage's Table 83.1."""
    n = 4
    beta_d, beta_o = np.array([[2.0, -1.0]]), np.array([[0.5, 3.0]])
    res = flow_effects(aspatial_sums(n), beta_d, beta_o)
    np.testing.assert_allclose(res["total"], beta_d + beta_o)
    np.testing.assert_allclose(res["intraunit"], (beta_d + beta_o) / n)
    np.testing.assert_allclose(res["origin"], (n - 1) / n * beta_o)
    np.testing.assert_allclose(res["destination"], (n - 1) / n * beta_d)
    np.testing.assert_allclose(res["network"], 0.0, atol=1e-12)


def test_the_effects_add_up():
    """The parts make the total, and the two sides the combined effects."""
    rng = np.random.default_rng(0)
    sums = FlowEffectSums(rook_grid_weights(3)[0])([0.3, -0.2], [0.2, 0.4], [0.1, -0.1])
    res = flow_effects(sums, *rng.standard_normal((3, 2, 2)))
    parts = res["origin"] + res["destination"] + res["intraunit"] + res["network"]
    np.testing.assert_allclose(res["total"], parts)
    for eff in EFFECT_KEYS:
        np.testing.assert_allclose(
            res[eff], res[f"dest_{eff}"] + res[f"orig_{eff}"], atol=1e-12
        )


def test_the_intraunit_coefficient_moves_only_its_own_flow():
    """Under ``A = I``, ``β_intra`` adds ``β_intra / n`` to the total and the intraunit effect."""
    n = 4
    betas = np.array([[1.0]]), np.array([[0.5]])
    with_intra = flow_effects(aspatial_sums(n), *betas, np.array([[2.0]]))
    without = flow_effects(aspatial_sums(n), *betas)
    for eff, change in (("intraunit", 2.0 / n), ("total", 2.0 / n), ("network", 0.0)):
        np.testing.assert_allclose(with_intra[eff] - without[eff], change, atol=1e-12)


def test_impacts_where_the_parameters_sum_past_one():
    """A stable posterior with every ``Σ|ρ|`` above 1 has impacts."""
    rho = (0.6, 0.5, -0.35)
    data = simulate_sar_flow(
        n=25,
        rho_d=rho[0],
        rho_o=rho[1],
        rho_w=rho[2],
        beta_d=[1.0],
        beta_o=[0.5],
        sigma=0.5,
        distribution="normal",
        seed=1,
    )
    model = SARFlow(
        data["y_vec"],
        data["X"],
        data["G"],
        col_names=data["col_names"],
        nonnegative_dependence=False,
    )
    model.fit(draws=200, tune=300, chains=1, progressbar=False, random_seed=0)
    draws = np.abs(np.array(model._spatial_draws(model.inference_data.posterior)))
    assert np.mean(draws.sum(axis=0) > 1.0) > 0.9
    _, samples = model.impacts(return_posterior_samples=True)
    truth = flow_effects(
        model._flow_effect_sums(*rho), np.array([[1.0]]), np.array([[0.5]])
    )
    for eff in ("total", "origin", "destination"):
        mean, sd = samples[eff].mean(), samples[eff].std()
        assert abs(mean - truth[eff][0, 0]) < 4 * sd


def test_calc_effects_reference_match():
    """End-to-end: impacts matches a hand-rolled LeSage solve at one draw."""
    n = 4
    data = simulate_sar_flow(
        n=n,
        rho_d=0.2,
        rho_o=0.15,
        rho_w=0.1,
        beta_d=[1.0],
        beta_o=[0.5],
        sigma=1.0,
        seed=3,
    )
    model = SARFlow(
        data["y_vec"],
        data["X"],
        data["G"],
        col_names=data["col_names"],
    )
    model.fit(draws=20, tune=20, chains=1, progressbar=False, random_seed=0)

    _, samples = model.impacts(return_posterior_samples=True)
    post = model.inference_data.posterior
    rho_d = float(post["rho_d"].values.reshape(-1)[0])
    rho_o = float(post["rho_o"].values.reshape(-1)[0])
    rho_w = float(post["rho_w"].values.reshape(-1)[0])
    beta = post["beta"].values.reshape(-1, len(model._feature_names))[0]
    k = model._k_d
    beta_d = beta[2 : 2 + k]
    beta_o = beta[2 + k : 2 + 2 * k]
    # Posterior β_intra (DGP value is 0, but the fitted draw is generally nonzero).
    beta_intra = beta[2 + 2 * k : 2 + 3 * k]

    N = n * n
    dmask, omask, imask = _reference_masks(n)
    Wd = sp.kron(sp.eye(n), model._W_sparse, format="csr")
    Wo = sp.kron(model._W_sparse, sp.eye(n), format="csr")
    Ww = sp.kron(model._W_sparse, model._W_sparse, format="csr")
    A = (sp.eye(N) - rho_d * Wd - rho_o * Wo - rho_w * Ww).tocsc()
    lu = sp.linalg.splu(A)

    for p in range(k):
        shock = np.zeros((N, n))
        shock[dmask] = beta_d[p]
        shock[omask] = beta_o[p]
        # X_intra = intra_indicator * X_dest, so shocking X_dest also shocks
        # the intra cell by β_intra (Thomas-Agnan & LeSage 2014, §83.5).
        shock[imask] = beta_d[p] + beta_o[p] + beta_intra[p]
        T_resp = lu.solve(shock)
        ref_total = T_resp.sum() / N
        ref_intra = T_resp[imask].sum() / N
        ref_origin = T_resp[omask].sum() / N
        ref_dest = T_resp[dmask].sum() / N
        ref_network = ref_total - ref_origin - ref_dest - ref_intra

        assert np.isclose(samples["total"][0, p], ref_total)
        assert np.isclose(samples["intraunit"][0, p], ref_intra)
        assert np.isclose(samples["origin"][0, p], ref_origin)
        assert np.isclose(samples["destination"][0, p], ref_dest)
        assert np.isclose(samples["network"][0, p], ref_network)


@pytest.mark.parametrize(
    "order",
    [
        [
            "intercept",
            "intra_indicator",
            "dest_a",
            "dest_b",
            "orig_a",
            "orig_b",
            "dist",
        ],
        ["intercept", "dest_a", "dest_b", "orig_a", "orig_b", "dist"],
        ["dist", "orig_a", "orig_b", "intra_b", "dest_a", "dest_b", "intercept"],
    ],
    ids=["no intra block", "no intra indicator", "another order"],
)
def test_impacts_find_the_columns_by_name(order):
    """The effects take each coefficient from its own column, wherever it sits."""
    n = 5
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, n))
    ones, diag = np.ones(n), np.eye(n).ravel()
    columns = {
        "intercept": np.ones(n * n),
        "intra_indicator": diag,
        "dest_a": np.kron(ones, a),
        "dest_b": np.kron(ones, b),
        "orig_a": np.kron(a, ones),
        "orig_b": np.kron(b, ones),
        "intra_b": diag * np.kron(ones, b),
        "dist": rng.normal(size=n * n),
    }
    coef = dict(zip(columns, [1.0, 9.0, 0.8, -0.3, 0.2, 0.5, 0.4, 7.0], strict=True))
    model = SARFlow(
        rng.normal(size=n * n),
        np.column_stack([columns[c] for c in order]),
        _row_standardized(np.ones((n, n)) - np.eye(n)),
        col_names=order,
    )
    out = model._flow_effects(np.array([[coef[c] for c in order]]))
    intra = [0.0, coef["intra_b"] if "intra_b" in order else 0.0]
    expected = flow_effects(
        aspatial_sums(n),
        np.array([[coef["dest_a"], coef["dest_b"]]]),
        np.array([[coef["orig_a"], coef["orig_b"]]]),
        np.array([intra]),
    )
    for key, value in expected.items():
        np.testing.assert_allclose(out[key], value, err_msg=key)
