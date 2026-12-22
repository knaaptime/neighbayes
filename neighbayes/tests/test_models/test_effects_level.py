"""The level of a panel with pooled effects, and of any effects beside an offset.

Pooled effects have mean zero, so the design carries the level.  A spatial
filter around a design without one makes ρ absorb the level instead, silently:
such a design is refused unless the user sets the effects' mean.  Period
effects and the flows' levels, which do carry the level, are centered on the
outcome's rate, ``log(mean(y) / mean(exposure))``, so the units of an offset's
exposure move the level and nothing else.
"""

from __future__ import annotations

import numpy as np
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
    return dgp.simulate_sar_negbin(n_side=6, T=T, rho=0.3, seed=seed, latent=False)


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("cls", [SARNegBin, SARZINB, SARHurdleNegBin])
def test_pooled_effects_need_a_level(cls, latent):
    d = _counts()
    kw = dict(y=d["y"], W=d["W_graph"], latent=latent, **PANEL, **RANDOM)
    slopes = d["X"][:, 1:]
    with pytest.raises(ValueError, match="unit_effect_mu"):
        cls(X=slopes, **kw)
    assert cls(X=d["X"], **kw)._count_fe_priors()["effect_mu"] == 0.0


def test_the_users_mean_lifts_the_refusal():
    d = _counts()
    m = SARNegBin(
        y=d["y"], X=d["X"][:, 1:], W=d["W_graph"], latent=False,
        priors={"unit_effect_mu": 0.7}, **PANEL, **RANDOM,
    )  # fmt: skip
    assert m._count_fe_priors()["effect_mu"] == 0.7


def test_dummies_that_sum_to_one_carry_the_level():
    d = _counts()
    group = np.tile(np.arange(N) % 3, T)
    X = np.column_stack([np.eye(3)[group], d["X"][:, 1:]])
    m = SARNegBin(y=d["y"], X=X, W=d["W_graph"], latent=False, **PANEL, **RANDOM)
    assert m._count_fe_priors()["effect_mu"] == 0.0


def test_other_panels_are_checked_too():
    d = _counts()
    slopes = d["X"][:, 1:]
    with pytest.raises(ValueError, match="unit_effect_mu"):
        NegBin(y=d["y"], X=slopes, W=d["W_graph"], **PANEL, **RANDOM)
    with pytest.raises(ValueError, match="unit_effect_mu"):
        SARProbit(
            y=(d["y"] > 1).astype(float), X=slopes, W=d["W_graph"], **PANEL, **RANDOM
        )
    # The hurdle's zero part has effects, and so a level, of its own.
    with pytest.raises(ValueError, match="unit_effect_mu_zero"):
        SARHurdleNegBin(
            y=d["y"], X=d["X"], X_zero=slopes, W=d["W_graph"], latent=False,
            **PANEL, **RANDOM,
        )  # fmt: skip
    # No effects, or period effects that carry the level: nothing to refuse.
    SARNegBin(y=d["y"], X=slopes, W=d["W_graph"], latent=False, **PANEL)
    SARNegBin(
        y=d["y"], X=slopes, W=d["W_graph"], latent=False, time_effects=True, **PANEL
    )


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
