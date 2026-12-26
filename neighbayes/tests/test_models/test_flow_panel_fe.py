"""Flow panels under fixed effects: absorbed columns, the NUTS Jacobian, effects.

Pair effects absorb every column fixed within a pair (intercept, intra
indicator, log distance).  Those are dropped before sampling, as the ordinary
panels drop theirs, and effects read beta back in the full design layout.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from neighbayes.dgp import simulate_sar_flow, simulate_sem_flow
from neighbayes.models import OLSFlow, SARFlow, SEMFlow
from neighbayes.samplers.flow._gaussian import SARFlowTarget, SEMFlowTarget
from neighbayes.tests.helpers import assert_same_posterior, effects_kwargs


def _data(effects_sigma=1.0):
    return simulate_sar_flow(
        n=6,
        T=3,
        seed=0,
        distribution="normal",
        beta_d=[1.0, -0.5],
        beta_o=[0.5, 0.3],
        pair_effects="fixed",
        pair_effect_sd=effects_sigma,
    )


@pytest.mark.parametrize(
    "effects, absorbed",
    [
        (0, []),
        (1, ["intercept", "intra_indicator", "log_distance"]),
        (2, ["intercept"]),
    ],
)
def test_absorbed_columns_are_dropped(effects, absorbed):
    d = _data()
    m = OLSFlow(
        y=d["y"],
        X=d["X"],
        W=d["G"],
        T=3,
        col_names=d["col_names"],
        **effects_kwargs(effects, "pair_effects"),
    )
    assert m._design_feature_names == list(d["col_names"])
    assert [c for c in d["col_names"] if c not in m._feature_names] == absorbed
    assert m._X.shape[1] == len(m._feature_names)
    assert np.all(np.abs(m._X).max(axis=0) > 0)


def test_time_invariant_attribute_warns():
    d = _data()
    X = d["X"].copy()
    N = 36
    j = d["col_names"].index("dest_x0")
    X[:, j] = np.tile(X[:N, j], 3)  # same in every period
    with pytest.warns(UserWarning, match="dest_x0"):
        OLSFlow(
            pair_effects="fixed", y=d["y"], X=X, W=d["G"], T=3, col_names=d["col_names"]
        )


def test_beta_layout_scatters_with_nan():
    d = _data()
    m = OLSFlow(
        pair_effects="fixed",
        y=d["y"],
        X=d["X"],
        W=d["G"],
        T=3,
        col_names=d["col_names"],
    )

    k = len(m._feature_names)
    draws = np.arange(2 * k, dtype=float).reshape(1, 2, k)

    class _V:
        values = draws

    full = m._beta_layout({"beta": _V()})
    assert full.shape == (2, len(m._design_feature_names))
    for j, name in enumerate(m._design_feature_names):
        if name in m._feature_names:
            np.testing.assert_array_equal(
                full[:, j], draws[0, :, m._feature_names.index(name)]
            )
        else:
            assert np.isnan(full[:, j]).all()


def test_flow_logdet_op_gradient():
    import pytensor
    import pytensor.tensor as pt

    from neighbayes._logdet._flow_aaa import FlowAAALogdet
    from neighbayes._ops import FlowLogdetOp

    W = sp.csr_matrix(_data()["G"].sparse)
    r = pt.dvector("r")
    value, _ = FlowLogdetOp(FlowAAALogdet(W))(r[0], r[1], r[2])
    f = pytensor.function([r], [value, pytensor.grad(value, r)])
    x0 = np.array([0.3, 0.2, 0.1])
    _, g = f(x0)
    h = 1e-6
    fd = [(f(x0 + h * e)[0] - f(x0 - h * e)[0]) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(g, fd, rtol=1e-6)
    # The fit against the dense determinant.
    n = W.shape[0]
    I = np.eye(n)
    Wd = W.toarray()
    A = (
        np.eye(n * n)
        - 0.3 * np.kron(I, Wd)
        - 0.2 * np.kron(Wd, I)
        - 0.1 * np.kron(Wd, Wd)
    )
    np.testing.assert_allclose(f(x0)[0], np.linalg.slogdet(A)[1], atol=1e-6)


@pytest.mark.parametrize("effects", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "cls, target", [(SARFlow, SARFlowTarget), (SEMFlow, SEMFlowTarget)]
)
def test_the_two_samplers_share_a_likelihood(cls, target, effects):
    """The PyMC model's is the Gibbs sampler's, Jacobian and fixed effects included."""
    d = _data()
    m = cls(
        d["y"],
        d["X"],
        d["G"],
        T=3,
        col_names=d["col_names"],
        **effects_kwargs(effects, "pair_effects"),
    )
    gibbs = target(
        m._W_sparse,
        m._y,
        m._X,
        m._unrestricted_logdet,
        T=3,
        **m._flow_fe_dims,
        **m._flow_gaussian_priors(),
    )
    model = m._build_pymc_model()
    terms = [model["obs"], *model.potentials]
    names = [f"{m._spatial_prefix}_{k}" for k in "dow"] + ["beta", "sigma"]
    likelihood = model.compile_logp(vars=terms)
    values = model.compile_fn(
        model.replace_rvs_by_values([model[k] for k in names]),
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    rng = np.random.default_rng(0)
    for _ in range(3):
        point = {
            k: v + 0.2 * rng.standard_normal(np.shape(v))
            for k, v in model.initial_point().items()
        }
        *rho, beta, sigma = values(point)
        rho, sigma = np.array(rho), np.array([sigma])
        gibbs.ld = gibbs.logdet(*rho)
        jacobian, _ = gibbs.jacobian(rho)
        want = gibbs.log_likelihood(rho[None], beta[None], sigma, np.array([jacobian]))
        absorbed = gibbs.Ntot - gibbs.n_eff
        np.testing.assert_allclose(
            likelihood(point), want.sum() + absorbed * np.log(sigma[0]), rtol=1e-10
        )


def test_gaussian_flow_priors_are_shared_and_data_scaled():
    """NUTS and the Gibbs sampler resolve the same data-scaled priors."""
    from neighbayes.samplers.flow._gaussian import SARFlowTarget

    d = _data()
    m = SARFlow(
        pair_effects="fixed",
        y=d["y"],
        X=d["X"],
        W=d["G"],
        T=3,
        col_names=d["col_names"],
    )
    pv = m._flow_gaussian_priors()
    assert pv["sigma2_alpha"] == 2.0
    np.testing.assert_allclose(pv["sigma2_beta"], np.var(m._y))
    tgt = SARFlowTarget(
        m._W_sparse,
        m._y,
        m._X,
        T=3,
        logdet=lambda *r: (0.0, np.zeros(3)),
        **pv,
    )
    np.testing.assert_array_equal(tgt.beta_sigma, pv["beta_sigma"])
    np.testing.assert_array_equal(tgt.beta_mu, pv["beta_mu"])
    # The defaults scale with y: rescaling y rescales every prior scale.
    m2 = SARFlow(
        pair_effects="fixed",
        y=1000 * d["y"],
        X=d["X"],
        W=d["G"],
        T=3,
        col_names=d["col_names"],
    )
    pv2 = m2._flow_gaussian_priors()
    np.testing.assert_allclose(pv2["beta_sigma"], 1000 * pv["beta_sigma"])
    np.testing.assert_allclose(pv2["sigma2_beta"], 1e6 * pv["sigma2_beta"])
    model = m._build_pymc_model()
    assert "sigma2" in [v.name for v in model.free_RVs]
    assert "sigma" in [v.name for v in model.deterministics]


def test_old_sigma_sigma_key_is_rejected():
    d = _data()
    m = OLSFlow(
        y=d["y"],
        X=d["X"],
        W=d["G"],
        T=3,
        col_names=d["col_names"],
        priors={"sigma_sigma": 10.0},
    )
    with pytest.raises(ValueError, match="sigma_sigma"):
        m._build_pymc_model()


@pytest.mark.validation
@pytest.mark.parametrize("cls", [SARFlow, SEMFlow])
def test_flow_panel_nuts_and_gibbs_agree(cls):
    """Same likelihood, same priors: the two samplers share a posterior."""
    par = "rho" if cls is SARFlow else "lam"
    simulate = simulate_sar_flow if cls is SARFlow else simulate_sem_flow
    d = simulate(
        n=8,
        T=3,
        seed=1,
        distribution="normal",
        beta_d=[1.0, -0.5],
        beta_o=[0.5, 0.3],
        pair_effects="fixed",
        pair_effect_sd=1.0,
        **{f"{par}_d": 0.3, f"{par}_o": 0.2, f"{par}_w": 0.1},
    )
    m = cls(d["y"], d["X"], d["G"], T=3, pair_effects="fixed", col_names=d["col_names"])
    kw = dict(tune=1000, chains=2, random_seed=0, progressbar=False)
    nuts = m.fit(sampler="nuts", draws=1500, **kw).posterior
    gibbs = m.fit(sampler="gibbs", draws=6000, **kw).posterior
    names = (f"{par}_d", f"{par}_o", f"{par}_w", "beta", "sigma")
    assert_same_posterior(nuts, gibbs, names)
