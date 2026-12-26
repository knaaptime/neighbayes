"""Bounds on the spatial parameter that exclude 0, near which every chain used to start.

A slice started outside its bounds raised, or stayed there: the separable
negative binomial flow returned draws the prior rules out.
"""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes import dgp, models

FLOWS = ["SARNegBinFlow", "SARPoissonFlow", "SARZINBFlow", "SARHurdleNegBinFlow"]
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


def _model(name, priors, separable):
    cls = getattr(models, name)
    if name in FLOWS:
        d = dgp.simulate_sar_poisson_flow(n=6, rho_d=0.4, rho_o=0.3, seed=3)
        y = np.asarray(d["y_vec"]).copy()
        y[::4] = 0  # the two-part models' zeros
        return cls(y, d["X"], d["G"], separable=separable, priors=priors)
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
