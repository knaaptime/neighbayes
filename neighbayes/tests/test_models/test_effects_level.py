"""The level of a panel with pooled effects, and of any effects beside an offset.

Pooled effects have mean zero, so the design carries the level.  A spatial
filter around a design without one makes ρ absorb the level instead, silently.
An array gets the constant it lacks; a formula that drops its intercept is
refused unless the user sets the effects' mean.  Period effects and the flows'
levels, which do carry the level, are centered on the outcome's rate,
``log(mean(y) / mean(exposure))``, so the units of an offset's exposure move the
level and nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neighbayes import dgp
from neighbayes.models import (
    SARZINB,
    NegBin,
    SARHurdleNegBin,
    SARNegBin,
    SARNegBinFlow,
    SARProbit,
)

N, T = 36, 3
PANEL = dict(N=N, T=T)
RANDOM = dict(unit_effects="random")


def _counts(seed=1):
    return dgp.simulate_sar_negbin(n_side=6, T=T, rho=0.3, seed=seed)


def _no_intercept(d, y=None, **kw):
    """Formula arguments for the counts' slopes alone, in a panel with random effects."""
    data = pd.DataFrame(d["X"][:, 1:], columns=["x1"]).assign(
        y=d["y"] if y is None else y,
        unit=np.tile(np.arange(N), T),
        time=np.repeat(np.arange(T), N),
    )
    return dict(
        formula="y ~ 0 + x1", data=data, W=d["W_graph"],
        unit_col="unit", time_col="time", **kw,
    )  # fmt: skip


@pytest.mark.parametrize("cls", [SARNegBin, SARZINB, SARHurdleNegBin])
def test_pooled_effects_need_a_level(cls):
    d = _counts()
    with pytest.raises(ValueError, match="unit_effect_mu"):
        cls(**_no_intercept(d, **RANDOM))
    for X in (d["X"], d["X"][:, 1:]):  # an array gets the constant it lacks
        m = cls(y=d["y"], X=X, W=d["W_graph"], **PANEL, **RANDOM)
        assert m._count_fe_priors()["effect_mu"] == 0.0


def test_the_users_mean_lifts_the_refusal():
    m = SARNegBin(**_no_intercept(_counts(), priors={"unit_effect_mu": 0.7}, **RANDOM))
    assert m._count_fe_priors()["effect_mu"] == 0.7


def test_dummies_that_sum_to_one_carry_the_level():
    d = _counts()
    group = np.tile(np.arange(N) % 3, T)
    X = np.column_stack([np.eye(3)[group], d["X"][:, 1:]])
    m = SARNegBin(y=d["y"], X=X, W=d["W_graph"], **PANEL, **RANDOM)
    assert m._count_fe_priors()["effect_mu"] == 0.0


def test_other_panels_are_checked_too():
    d = _counts()
    with pytest.raises(ValueError, match="unit_effect_mu"):
        NegBin(**_no_intercept(d, **RANDOM))
    with pytest.raises(ValueError, match="unit_effect_mu"):
        SARProbit(**_no_intercept(d, y=(d["y"] > 1).astype(float), **RANDOM))
    # The hurdle's zero part has effects, and so a level, of its own.
    kw = _no_intercept(d, **RANDOM) | {"formula": "y ~ x1"}
    with pytest.raises(ValueError, match="unit_effect_mu_zero"):
        SARHurdleNegBin(formula_zero="~ 0 + x1", **kw)
    # No effects, or period effects that carry the level: nothing to refuse.
    SARNegBin(**_no_intercept(d))
    SARNegBin(**_no_intercept(d, time_effects=True))


@pytest.mark.parametrize("cls", [SARNegBin, SARZINB, SARHurdleNegBin])
def test_period_levels_are_centered_on_the_rate(cls):
    d = _counts()
    o = np.random.default_rng(0).normal(size=N * T)
    kw = dict(y=d["y"], X=d["X"], W=d["W_graph"], time_effects=True, **PANEL)

    def level(**extra):
        return cls(**kw, **extra)._count_fe_priors()["time_effect_mu"]

    y = d["y"][d["y"] > 0] if cls is SARHurdleNegBin else d["y"]
    e = np.exp(o)[d["y"] > 0] if cls is SARHurdleNegBin else np.exp(o)
    np.testing.assert_allclose(level(), np.log(y.mean()))
    np.testing.assert_allclose(level(offset=o), np.log(y.mean() / e.mean()))
    np.testing.assert_allclose(level(offset=o + 11.0), level(offset=o) - 11.0)


def test_flow_levels_are_centered_on_the_rate():
    d = dgp.simulate_sar_negbin_flow(n=9, rho_w=-0.06, seed=2)
    y = np.asarray(d["y_vec"])
    kw = dict(
        y=y, X=d["X"], W=d["G"], col_names=d["col_names"], separable=True,
        origin_effects="random",
    )  # fmt: skip

    def mean(offset):
        return SARNegBinFlow(offset=offset, **kw)._flow_levels().sets[0].mu

    o = np.random.default_rng(0).normal(size=y.size)
    np.testing.assert_allclose(mean(o), np.log(y.mean() / np.exp(o).mean()))
    np.testing.assert_allclose(mean(o + 11.0), mean(o) - 11.0)
