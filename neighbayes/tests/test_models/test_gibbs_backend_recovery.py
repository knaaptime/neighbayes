"""The NumPy and JAX Gibbs samplers draw from the same posterior.

A check of each backend against the truth needs tolerances wide enough for a
posterior's own error, and a backend that samples a slightly different target
passes it.  Comparing the backends with each other can be tight: the tolerances
below sit several times above the difference between two such fits, and well
below the size of the errors this comparison has caught.
"""

from __future__ import annotations

import numpy as np
import pytest

import neighbayes.models as models
from neighbayes import dgp
from neighbayes.models import SARNegBinFlow

pytestmark = [pytest.mark.slow, pytest.mark.recovery]

BACKENDS = ["numpy", "jax"]
DRAWS, TUNE, CHAINS = 1000, 1000, 2


def _assert_backends_agree(posteriors, tols, label):
    """Assert two backends' posterior means match, parameter by parameter."""
    a_post, b_post = posteriors["numpy"], posteriors["jax"]
    for name, tol in tols.items():
        a = np.atleast_1d(a_post[name].mean(("chain", "draw")).values)
        b = np.atleast_1d(b_post[name].mean(("chain", "draw")).values)
        assert np.allclose(a, b, atol=tol), (
            f"{label} backends disagree on {name}: "
            f"numpy={np.round(a, 4)} jax={np.round(b, 4)} (atol={tol})"
        )


_CASES = {
    "SARLogit": (
        lambda: dgp.simulate_sar_logit(n_side=30, rho=0.4, beta=[0.3, 1.0], seed=42),
        {"rho": 0.05, "beta": 0.05},
    ),
    "SARNegBin": (
        lambda: dgp.simulate_sar_negbin(
            n_side=32, rho=0.4, beta=[0.5, 0.8], alpha=2.0, seed=42
        ),
        {"rho": 0.05, "beta": 0.05, "alpha": 0.15},
    ),
    "SARZINB": (
        lambda: dgp.simulate_sar_zinb(
            n_side=18, rho=0.4, rho_zero=0.3, beta=[1.0, 0.6], beta_zero=[0.3, 1.0],
            alpha=2.0, seed=3,
        ),
        {"rho": 0.08, "rho_zero": 0.08, "alpha": 0.25, "beta": 0.10, "beta_zero": 0.08},
    ),
}  # fmt: skip


@pytest.mark.validation
@pytest.mark.parametrize("name", list(_CASES))
def test_backends_agree(name):
    simulate, tols = _CASES[name]
    d = simulate()
    kw = {"X_zero": d["X_zero"]} if "X_zero" in d else {}
    model = getattr(models, name)(y=d["y"], X=d["X"], W=d["W_sparse"], **kw)
    posteriors = {
        backend: model.fit(
            backend=backend,
            draws=2 * DRAWS,
            tune=TUNE,
            chains=4,
            n_jobs=4,
            random_seed=42,
            progressbar=False,
        ).posterior
        for backend in BACKENDS
    }
    _assert_backends_agree(posteriors, tols, name)


# ----------------------------------------------------------------------
# Separable NB flow
# ----------------------------------------------------------------------
#
# This one is not decoration.  An earlier JAX flow kernel fit a permuted
# system (a transposed Kronecker solve) and reported rho_d = -0.21 against a
# true +0.35 with R-hat = 1.00 — converged, and wrong.  The structured JAX
# kernels are pinned against dense algebra in ``test_flow_structured.py``;
# this test is the end-to-end backstop that both backends agree.


@pytest.fixture(scope="module")
def nb_flow_sep_data():
    """Separable NB flow counts on a 20x20 origin-destination grid (N=400)."""
    from neighbayes.dgp import simulate_sar_negbin_flow

    return simulate_sar_negbin_flow(
        n=20, rho_d=0.35, rho_o=0.25, alpha=2.0, seed=7, separable=True
    )


@pytest.mark.validation
def test_nb_flow_separable_backends_agree(nb_flow_sep_data):
    """Both separable-flow backends must sample the same posterior."""

    d = nb_flow_sep_data
    posteriors = {}
    for backend in BACKENDS:
        model = SARNegBinFlow(
            d["y_vec"], d["X"], d["G"], separable=True, col_names=d["col_names"]
        )
        posteriors[backend] = model.fit(
            draws=DRAWS,
            tune=TUNE // 2,
            chains=CHAINS,
            random_seed=11,
            backend=backend,
            progressbar=False,
        ).posterior

    _assert_backends_agree(
        posteriors,
        {"rho_d": 0.08, "rho_o": 0.08, "alpha": 0.30},
        "sar_negbin_separable",
    )


def test_nb_flow_separable_jax_recovers_and_mixes(nb_flow_sep_data):
    """The JAX flow backend must recover rho and actually mix.

    The pre-fix sampler produced ESS in the single digits with sign-flipped
    rho; both halves of that failure are pinned here.
    """
    import arviz as az

    d = nb_flow_sep_data
    idata = SARNegBinFlow(
        d["y_vec"], d["X"], d["G"], separable=True, col_names=d["col_names"]
    ).fit(
        draws=DRAWS,
        tune=TUNE // 2,
        chains=CHAINS,
        random_seed=11,
        backend="jax",
        progressbar=False,
    )

    for name, truth in (("rho_d", 0.35), ("rho_o", 0.25)):
        hat = float(idata.posterior[name].mean())
        assert abs(hat - truth) < 0.20, f"flow[jax] {name}: {hat:.3f} vs {truth}"
        ess = float(az.ess(idata, var_names=[name])[name])
        assert ess > 100, f"flow[jax] {name} ESS={ess:.0f} too low (sampler stuck?)"
