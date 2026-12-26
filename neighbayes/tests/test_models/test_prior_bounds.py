"""Bounds on the spatial parameter that exclude 0, near which every chain used to start.

A slice started outside its bounds raised, or stayed there: the separable
negative binomial flow returned draws the prior rules out.  The unrestricted
Gaussian flows took no bounds at all.
"""

from __future__ import annotations

import numpy as np
import pymc as pm
import pytest

from neighbayes import dgp, models

FLOWS = ["SARNegBinFlow", "SARPoissonFlow", "SARZINBFlow", "SARHurdleNegBinFlow"]
UNRESTRICTED = ["SARFlow", "SEMFlow", "SARNegBinFlow"]
UNITS = {
    "SAR": "sar",
    "SEM": "sem",
    "SARLogit": "sar_logit",
    "SEMProbit": "sem_probit",
    "SARNegBin": "sar_negbin",
    "SARZINB": "sar_zinb",
    "SARHurdleNegBin": "sar_hurdle_negbin",
}
JAX = pytest.mark.requires_jax


def _model(name, priors, separable, **kw):
    cls = getattr(models, name)
    if name.endswith("Flow"):
        d = dgp.simulate_sar_poisson_flow(n=6, rho_d=0.4, rho_o=0.3, seed=3)
        y = np.asarray(d["y_vec"]).copy()
        y[::4] = 0  # the two-part models' zeros
        return cls(y, d["X"], d["G"], separable=separable, priors=priors, **kw)
    d = getattr(dgp, f"simulate_{UNITS[name]}")(n_side=6, seed=3)
    zero = {"X_zero": d["X_zero"]} if "X_zero" in d else {}
    return cls(y=d["y"], X=d["X"], W=d["W_sparse"], priors=priors, **zero)


@pytest.mark.parametrize("bounds", [(0.2, 0.9), (-0.9, -0.2)])
@pytest.mark.parametrize(
    "name, separable, backend",
    [(name, True, "numpy") for name in (*UNITS, *FLOWS)]
    + [pytest.param("SARNegBinFlow", True, "jax", marks=JAX)],
)
def test_draws_stay_inside_the_prior(name, separable, backend, bounds):
    par = "lam" if name.startswith("SEM") else "rho"
    two_part = "ZINB" in name or "Hurdle" in name
    suffixes = ("", "_zero") if two_part else ("",)
    priors = {
        f"{par}_{end}{suffix}": value
        for suffix in suffixes
        for end, value in zip(("lower", "upper"), bounds)
    }
    post = (
        _model(name, priors, separable)
        .fit(
            draws=20, tune=20, chains=2, random_seed=1, progressbar=False,
            backend=backend,
        )
        .posterior
    )  # fmt: skip
    for suffix in suffixes:
        for key in ("rho_d", "rho_o") if name in FLOWS else (par,):
            draws = post[f"{key}{suffix}"].values
            assert bounds[0] < draws.min() and draws.max() < bounds[1]
            assert np.ptp(draws) > 0.0


@pytest.mark.parametrize(
    "nonnegative, bounds, held",
    [
        (True, (0.1, 0.25), (0.1, 0.25)),
        (True, (-0.5, 0.2), (0.0, 0.2)),
        (False, (0.2, 0.9), (0.2, 0.9)),
        (False, (-0.9, -0.2), (-0.9, -0.2)),
    ],
)
@pytest.mark.parametrize("name", UNRESTRICTED)
def test_the_unrestricted_flows_take_the_bounds(name, nonnegative, bounds, held):
    """On Gibbs and, where the model has one, on the PyMC model."""
    par = "lam" if name == "SEMFlow" else "rho"
    model = _model(
        name,
        {f"{par}_lower": bounds[0], f"{par}_upper": bounds[1]},
        separable=False,
        nonnegative_dependence=nonnegative,
    )
    names = [f"{par}_{k}" for k in "dow"]
    post = model.fit(
        draws=40, tune=40, chains=2, random_seed=1, progressbar=False, backend="numpy"
    ).posterior
    for key in names:
        draws = post[key].values
        assert held[0] <= draws.min() and draws.max() <= held[1]
        assert np.ptp(draws) > 0.0
    if name == "SEMFlow":  # Gibbs only
        return
    pymc_model = model._build_pymc_model()
    assert np.isfinite(pymc_model.compile_logp()(pymc_model.initial_point()))
    prior = pm.draw([pymc_model[key] for key in names], 500, random_seed=0)
    assert held[0] <= np.min(prior) and np.max(prior) <= held[1]
    assert np.ptp(prior) > 0.9 * (held[1] - held[0])
