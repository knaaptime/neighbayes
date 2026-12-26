"""The flow simulators against their equations, on data they return themselves."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neighbayes import dgp

N_UNITS = 6
ORIGIN, DESTINATION = np.divmod(np.arange(N_UNITS**2), N_UNITS)


def _block(data, side):
    """The design's ``dest_`` or ``orig_`` columns."""
    keep = [name.startswith(side) for name in data["col_names"]]
    return data["X"][:, keep]


@pytest.mark.parametrize("simulate", [dgp.simulate_sar_flow, dgp.simulate_sem_flow])
@pytest.mark.parametrize("beta_o", [[0.3, 0.2], [0.3]])
@pytest.mark.parametrize("given", [False, True])
def test_origin_attributes_enter_the_design(simulate, beta_o, given):
    k_o = len(beta_o)
    X = np.random.default_rng(1).standard_normal((N_UNITS, 2 + k_o)) if given else None
    d = simulate(n=N_UNITS, beta_d=[1.0, 0.5], beta_o=beta_o, X=X, seed=0)
    np.testing.assert_array_equal(_block(d, "dest_"), d["X_regional_d"][DESTINATION])
    np.testing.assert_array_equal(_block(d, "orig_"), d["X_regional_o"][ORIGIN])
    if given:
        np.testing.assert_array_equal(d["X_regional_o"], X[:, 2:])


def test_one_attribute_set_serves_both_sides():
    X = np.random.default_rng(1).standard_normal((N_UNITS, 2))
    d = dgp.simulate_sar_flow(n=N_UNITS, beta_d=[1.0, 0.5], beta_o=[0.3, 0.2], X=X)
    np.testing.assert_array_equal(d["X_regional_o"], X)


@pytest.mark.parametrize("simulate", [dgp.simulate_ols_flow, dgp.simulate_sem_flow])
def test_hetero_disturbance_scale(simulate):
    """Each flow's sd is ``sigma·sqrt(1 + ‖x_dest‖² + ‖x_orig‖²)``."""
    call = {"n": N_UNITS, "seed": 3, "sigma": 0.5, "distribution": "normal"}
    if simulate is dgp.simulate_sem_flow:
        call |= {"lam_d": 0.0, "lam_o": 0.0, "lam_w": 0.0}
    even, uneven = simulate(**call), simulate(**call, err_hetero=True)
    Xb = even["X"] @ np.array([0.0, 0.0, 1.0, 1.0, 0.0, -0.5])
    sd = np.sqrt(
        1.0
        + np.sum(even["X_regional_d"][DESTINATION] ** 2, axis=1)
        + np.sum(even["X_regional_o"][ORIGIN] ** 2, axis=1)
    )
    np.testing.assert_allclose(uneven["y_vec"] - Xb, sd * (even["y_vec"] - Xb))


@pytest.mark.parametrize(
    "simulate",
    [dgp.simulate_sar_flow, dgp.simulate_sem_flow, dgp.simulate_sar_negbin_flow],
)
def test_a_cross_section_is_a_panels_first_period(simulate):
    one = simulate(n=N_UNITS, seed=4)
    two = simulate(n=N_UNITS, seed=4, T=2)
    np.testing.assert_array_equal(one["y_vec"], two["y"][: N_UNITS**2])
    np.testing.assert_array_equal(one["X"], two["X"][: N_UNITS**2])


@pytest.mark.parametrize(
    "simulate, prefix",
    [
        (dgp.simulate_sar_flow, "rho"),
        (dgp.simulate_sem_flow, "lam"),
        (dgp.simulate_sar_negbin_flow, "rho"),
        (dgp.simulate_sar_poisson_flow, "rho"),
    ],
)
def test_separable_sets_the_network_parameter(simulate, prefix):
    default = simulate(n=N_UNITS, seed=0, separable=True)
    assert default[f"{prefix}_w"] == pytest.approx(-0.3 * 0.2)
    d = simulate(n=N_UNITS, seed=0, separable=True, **{f"{prefix}_d": 0.5})
    assert d[f"{prefix}_w"] == pytest.approx(-0.5 * 0.2)
    with pytest.raises(TypeError, match="leave it out"):
        simulate(n=N_UNITS, separable=True, **{f"{prefix}_w": 0.1})


def test_one_coefficient_serves_every_attribute():
    d = dgp.simulate_sar_negbin_flow(n=N_UNITS, k=3, beta_d=0.4, k_o=1, beta_o=0.2)
    np.testing.assert_array_equal(d["beta_d"], [0.4] * 3)
    np.testing.assert_array_equal(d["beta_o"], [0.2])
    with pytest.raises(ValueError, match="1 coefficients for 3 attributes"):
        dgp.simulate_sar_negbin_flow(n=N_UNITS, k_d=3, beta_d=[0.4])


def test_origin_and_destination_levels_last_through_a_panel():
    call = {"n": N_UNITS, "T": 3, "seed": 5, "rho_d": 0.0, "rho_o": 0.0, "rho_w": 0.0}
    d = dgp.simulate_sar_negbin_flow(
        **call, origin_effect_sd=0.5, destination_effect_sd=0.3
    )
    beta = np.r_[0.0, 0.0, np.ones(4), 0.0, 0.0, -0.5]
    level = (np.log(d["lambda"]) - d["X"] @ beta).reshape(3, -1)
    expected = d["origin_effect"][ORIGIN] + d["destination_effect"][DESTINATION]
    np.testing.assert_allclose(level, np.tile(expected, (3, 1)), atol=1e-12)


def test_correlated_effects_need_a_panel():
    with pytest.raises(ValueError, match="needs a panel"):
        dgp.simulate_sar_negbin_flow(n=N_UNITS, fe_x_corr=0.5)


def test_stability_warning_uses_the_separable_bound():
    """``(I − r_o W) ⊗ (I − r_d W)`` is stable when each factor is."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dgp.simulate_sar_flow(n=N_UNITS, rho_d=0.7, rho_o=0.6, separable=True)
    with pytest.warns(UserWarning, match="stability"):
        dgp.simulate_sar_negbin_flow(n=N_UNITS, rho_d=0.7, rho_o=0.2, rho_w=0.15)
