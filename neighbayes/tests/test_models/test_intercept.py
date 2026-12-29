"""An array ``X`` without a constant gets one, as a formula does.

Under a row-standardized ``W`` the constant is its own spatial lag, so without it
the spatial parameter takes up the outcome's level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neighbayes import dgp, models
from neighbayes.models import SAR, SARZINB, Level, Multilevel, SARFlow, SEMProbit
from neighbayes.models._base._shared import with_constant

N = 49


@pytest.fixture(scope="module")
def data():
    """An outcome with a level of 3 and no spatial dependence."""
    _, W = dgp.utils.rook_grid_weights(7)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(N, 2)), columns=["x1", "x2"])
    df["y"] = 3 + 0.5 * df["x1"] + rng.normal(size=N)
    return df, W


def _outcome(cls, y):
    name = cls.__name__
    if "Logit" in name or "Probit" in name:
        return (y > 3).astype(float)
    return np.round(np.abs(y)) if "NegBin" in name or "ZINB" in name else y


@pytest.mark.parametrize(
    "name",
    ["OLS", "SLX", "SAR", "SEM", "SDM", "SDEM", "SARTobit", "SARLogit", "NegBin"]
    + ["SARNegBin", "SEMProbit", "SARZINB", "SARHurdleNegBin"],
)
def test_arrays_get_the_design_a_formula_builds(name, data):
    df, W = data
    cls = getattr(models, name)
    df = df.assign(y=_outcome(cls, df["y"].to_numpy()))
    by_formula = cls(formula="y ~ x1 + x2", data=df, W=W)
    by_array = cls(y=df["y"], X=df[["x1", "x2"]], W=W)
    assert by_array._feature_names == ["Intercept", "x1", "x2"]
    assert by_array._feature_names == by_formula._feature_names
    np.testing.assert_array_equal(by_array._X, by_formula._X)
    np.testing.assert_array_equal(by_array._WX, by_formula._WX)


def test_the_level_is_not_read_as_dependence(data):
    df, W = data
    fit = dict(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    X = df[["x1"]]
    rho = [
        SAR(y=df["y"], X=x, W=W).fit(**fit).posterior["rho"].to_numpy()
        for x in (X, X.assign(one=1.0)[["one", "x1"]])
    ]
    np.testing.assert_array_equal(*rho)
    assert abs(rho[0].mean()) < 0.3  # 0.87 without the constant


def test_a_design_with_a_constant_is_left_alone():
    x = np.random.default_rng(0).normal(size=(12, 1))
    dummies = np.eye(3)[np.arange(12) % 3]
    for X in (np.c_[x, np.ones(12)], np.c_[x, 2 * np.ones(12)], np.c_[dummies, x]):
        names = [f"x{j}" for j in range(X.shape[1])]
        assert with_constant(X, names) == (X, names)
    for X in (x, dummies[:, 1:], np.c_[np.zeros(12), x], np.empty((12, 0))):
        out, names = with_constant(X, [f"x{j}" for j in range(X.shape[1])])
        np.testing.assert_array_equal(out, np.c_[np.ones(12), X])
        assert names[0] == "Intercept" and len(names) == out.shape[1]


def test_unnamed_columns_keep_their_numbers(data):
    df, W = data
    m = SAR(y=df["y"], X=df[["x1", "x2"]].to_numpy(), W=W)
    assert m._feature_names == ["Intercept", "x0", "x1"]


def test_a_formula_can_still_drop_it(data):
    df, W = data
    for formula in ("y ~ 0 + x1", "y ~ x1 - 1"):
        assert SAR(formula=formula, data=df, W=W)._feature_names == ["x1"]


def test_fixed_effects_absorb_it():
    d = dgp.simulate_sar(N=N, T=3, n_side=7, unit_effects="fixed", seed=0)
    m = SAR(y=d["y"], X=d["X"][:, 1:], W=d["W_graph"], N=N, T=3, unit_effects="fixed")
    assert m._feature_names == ["x0"]


def test_the_zero_part_gets_one(data):
    df, W = data
    y = np.round(np.abs(df["y"].to_numpy())) * (df["x2"] > -1)
    m = SARZINB(y=y, X=df[["x1"]], X_zero=df[["x2"]], W=W)
    assert m._sel_feature_names == ["Intercept", "x2"]


def test_units_with_repeated_observations_get_one(data):
    df, W = data
    twice = pd.concat([df, df])
    m = SEMProbit(
        y=(twice["y"] > 3).astype(float), X=twice[["x1"]], W=W,
        units=np.tile(np.arange(N), 2), unit_effects="spatial",
    )  # fmt: skip
    assert m._feature_names == ["Intercept", "x1"]


def test_only_the_units_of_a_multilevel_model_get_one():
    d = dgp.simulate_multilevel(
        n_side=8, blocks=(2,), processes=("SAR", "SAR"),
        rhos=(0.3, 0.3), sigmas=(1.0, 0.5), seed=0,
    )  # fmt: skip
    up = d["levels"][0]
    m = Multilevel(
        Level(y=d["y"], X=d["X"][:, 1:], W=d["W_sparse"]),
        Level(X=up["X"], W=up["W_sparse"], groups=d["parent"]),
    )
    assert m._levels[0].names[0] == "Intercept"
    assert "Intercept" not in m._levels[1].names


def test_flows_get_one():
    d = dgp.simulate_sar_flow(n=5, seed=0)
    full = SARFlow(d["y_vec"], d["X"], d["G"], col_names=d["col_names"])
    slopes = SARFlow(d["y_vec"], d["X"][:, 1:], d["G"], col_names=d["col_names"][1:])
    assert slopes._feature_names == full._feature_names
    np.testing.assert_array_equal(slopes._X, full._X)


def test_a_flows_zero_part_gets_one():
    d = dgp.simulate_sar_zinb_flow(n=6, seed=0, separable=True)
    m = models.SARZINBFlow(
        d["y_vec"], d["X"], d["G"], col_names=d["col_names"],
        X_zero=d["X"][:, 1:2], separable=True,
    )  # fmt: skip
    assert m._sel_feature_names == ["intercept", "z0"]


@pytest.mark.parametrize("as_array", [False, True])
def test_new_units_may_leave_it_out(as_array, data):
    df, W = data
    X = df[["x1", "x2"]].to_numpy() if as_array else df[["x1", "x2"]]
    m = SAR(y=df["y"], X=X, W=W)
    m._idata = object()
    full = np.c_[np.ones(N), df[["x1", "x2"]].to_numpy()]
    np.testing.assert_array_equal(m._new_design(X), full)
    if as_array:
        np.testing.assert_array_equal(m._new_design(full), full)
    else:
        np.testing.assert_array_equal(m._new_design(X.assign(Intercept=1.0)), full)


def test_a_prior_of_the_wrong_length_names_the_columns(data):
    df, W = data
    m = SAR(y=df["y"], X=df[["x1", "x2"]], W=W, priors={"beta_mu": np.zeros(2)})
    with pytest.raises(ValueError, match=r"2 values for the 3 columns \['Intercept'"):
        m._resolved_beta_cov()
