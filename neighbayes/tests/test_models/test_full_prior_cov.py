"""The full prior covariance of the coefficients reaches every sampler.

Gelman et al.'s (2008) default prior is independent on the centered inputs, so
on the design's own coefficients it has a full covariance.  The default's
off-diagonal terms are small (the intercept's scale dwarfs a slope's), so a
sampler that kept only the diagonal would still look right at the default.
Here the default is replaced by a tight prior with strong correlations, which
dominates any likelihood: every Gibbs path's posterior must then reproduce the
prior's mean, scale and correlation, and every NUTS build must place it as an
``MvNormal``.
"""

from __future__ import annotations

import numpy as np
import pytest

import neighbayes.models._base._shared as shared
import neighbayes.models.cross_section.multilevel as multilevel_mod
from neighbayes import dgp

MU, SD, CORR = 0.2, 1e-4, 0.8


def _tight(y, design, feature_names, scale=2.5, intercept_scale=10.0, link="identity"):
    k = design.shape[1]
    R = np.full((k, k), CORR)
    np.fill_diagonal(R, 1.0)
    return np.full(k, MU), SD**2 * R


@pytest.fixture
def tight_prior(monkeypatch):
    monkeypatch.setattr(shared, "gelman_default_beta_cov", _tight)
    monkeypatch.setattr(multilevel_mod, "gelman_default_beta_cov", _tight)


# -- the models ----------------------------------------------------------------


def _count_panel():
    from neighbayes.models import SARNegBin

    d = dgp.simulate_sar_negbin(n_side=10, T=4, rho=0.4, seed=3, latent=False)
    return SARNegBin(y=d["y"], X=d["X"], W=d["W_graph"], N=100, T=4, latent=False)


def _two_part(cls_name, latent, T=None):
    from neighbayes import models

    cls = getattr(models, cls_name)
    sim = (
        dgp.simulate_sar_zinb
        if cls_name == "SARZINB"
        else dgp.simulate_sar_hurdle_negbin
    )
    panel = {} if T is None else {"T": T}
    d = sim(n_side=10 if T else 15, rho=0.3, seed=5, latent=latent, **panel)
    shape = {} if T is None else {"N": 100, "T": T}
    return cls(
        y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], latent=latent, **shape
    )


def _re_panel(cls_name):
    from neighbayes import models

    sim = dgp.simulate_sar if cls_name == "SAR" else dgp.simulate_sem
    d = sim(n_side=10, T=4, unit_effects="random", unit_effect_sd=0.5, seed=1)
    cls = getattr(models, cls_name)
    return cls(unit_effects="random", y=d["y"], X=d["X"], W=d["W_graph"], N=100, T=4)


def _gaussian_flow(cls_name):
    from neighbayes.models import SARFlow, SEMFlow

    if cls_name == "SARFlow":
        d, cls = dgp.simulate_sar_flow(n=8, seed=1, distribution="normal"), SARFlow
    else:
        d, cls = dgp.simulate_sem_flow(n=8, seed=1, distribution="normal"), SEMFlow
    return cls(d["y_vec"], d["X"], d["G"], col_names=d["col_names"])


def _count_flow(cls_name, separable=True):
    from neighbayes import models

    cls = getattr(models, cls_name)
    if cls_name == "SARPoissonFlow":
        d = dgp.simulate_sar_poisson_flow(n=10, seed=6, separable=separable)
    elif cls_name == "SARZINBFlow":
        d = dgp.simulate_sar_zinb_flow(n=10, seed=7, separable=True)
    elif cls_name == "SARHurdleNegBinFlow":
        d = dgp.simulate_sar_hurdle_negbin_flow(n=10, seed=7, separable=True)
    else:
        d = dgp.simulate_sar_negbin_flow(n=10, seed=5, separable=separable)
    y = d["y_vec"] if "y_vec" in d else d["y"]
    kw = {} if cls_name == "NegBinFlow" else {"separable": separable}
    return cls(y=y, X=d["X"], W=d["G"], col_names=d["col_names"], **kw)


def _multilevel():
    from neighbayes.tests.test_models.test_multilevel import _data, _model

    return _model(_data(n_side=8, blocks=(2,), processes=("SAR", "SAR"), seed=11))


#: (name, model factory, coefficient vectors to check, fit keywords)
GIBBS = [
    ("count_panel", _count_panel, ("beta",), {}),
    ("zinb_panel", lambda: _two_part("SARZINB", False, T=4), ("beta", "beta_zero"), {}),
    (
        "hurdle_panel",
        lambda: _two_part("SARHurdleNegBin", False, T=4),
        ("beta", "beta_zero"),
        {},
    ),
    ("latent_zinb", lambda: _two_part("SARZINB", True), ("beta", "beta_zero"), {}),
    (
        "latent_hurdle",
        lambda: _two_part("SARHurdleNegBin", True),
        ("beta", "beta_zero"),
        {},
    ),
    ("sar_re_panel", lambda: _re_panel("SAR"), ("beta",), {}),
    ("sem_re_panel", lambda: _re_panel("SEM"), ("beta",), {}),
    ("sar_flow", lambda: _gaussian_flow("SARFlow"), ("beta",), {}),
    ("sem_flow", lambda: _gaussian_flow("SEMFlow"), ("beta",), {}),
    ("negbin_flow", lambda: _count_flow("NegBinFlow"), ("beta",), {}),
    ("sar_negbin_flow_exact", lambda: _count_flow("SARNegBinFlow"), ("beta",), {}),
    (
        "sar_negbin_flow_exact_jax",
        lambda: _count_flow("SARNegBinFlow"),
        ("beta",),
        {"backend": "jax"},
    ),
    (
        "sar_negbin_flow_unrestricted",
        lambda: _count_flow("SARNegBinFlow", separable=False),
        ("beta",),
        {},
    ),
    (
        "sar_negbin_flow_unrestricted_jax",
        lambda: _count_flow("SARNegBinFlow", separable=False),
        ("beta",),
        {"backend": "jax"},
    ),
    ("poisson_flow", lambda: _count_flow("SARPoissonFlow"), ("beta",), {}),
    ("zinb_flow", lambda: _count_flow("SARZINBFlow"), ("beta", "beta_zero"), {}),
    (
        "zinb_flow_jax",
        lambda: _count_flow("SARZINBFlow"),
        ("beta", "beta_zero"),
        {"backend": "jax"},
    ),
    (
        "hurdle_flow",
        lambda: _count_flow("SARHurdleNegBinFlow"),
        ("beta", "beta_zero"),
        {},
    ),
    (
        "hurdle_flow_jax",
        lambda: _count_flow("SARHurdleNegBinFlow"),
        ("beta", "beta_zero"),
        {"backend": "jax"},
    ),
    ("multilevel", _multilevel, ("beta_0", "beta_1"), {}),
]


def _flat(post, name):
    v = post[name].values
    return v.reshape(v.shape[0] * v.shape[1], -1)


@pytest.mark.parametrize(
    "factory, names, kw",
    [
        pytest.param(
            f, n, kw, id=i, marks=[pytest.mark.requires_jax] if "jax" in i else []
        )
        for i, f, n, kw in GIBBS
    ],
)
def test_gibbs_posterior_is_the_tight_correlated_prior(tight_prior, factory, names, kw):
    """Under a prior that swamps the data, the posterior of every coefficient
    vector is that prior: its mean, its scale and its correlation 0.8."""
    m = factory()
    post = m.fit(
        draws=400, tune=400, chains=1, random_seed=2, progressbar=False, **kw
    ).posterior
    for name in names:
        b = _flat(post, name)
        if b.shape[1] < 2:
            continue
        np.testing.assert_allclose(b.mean(axis=0), MU, atol=1.5 * SD, err_msg=name)
        np.testing.assert_allclose(b.std(axis=0), SD, rtol=0.35, err_msg=name)
        C = np.corrcoef(b.T)
        off = C[~np.eye(C.shape[0], dtype=bool)]
        assert np.all((off > 0.6) & (off < 0.95)), f"{name}: correlations {off}"


#: Models fitted by NUTS (some only by NUTS): the build places the full prior.
def _tobit(cls_name):
    from neighbayes import models

    sim = {"SARTobit": dgp.simulate_sar_tobit, "SEMTobit": dgp.simulate_sem_tobit}
    sim = sim.get(cls_name, dgp.simulate_sdm_tobit)
    d = sim(n_side=8, seed=3)
    return getattr(models, cls_name)(y=d["y"], X=d["X"], W=d["W_graph"])


def _dynamic_panel():
    from neighbayes.models import SAR

    d = dgp.simulate_sar(n_side=8, T=5, dynamic=True, seed=2)
    return SAR(dynamic=True, y=d["y"], X=d["X"], W=d["W_graph"], N=64, T=5)


NUTS = [
    ("count_panel", _count_panel, ("beta",)),
    ("zinb_panel", lambda: _two_part("SARZINB", False, T=4), ("beta", "beta_zero")),
    (
        "hurdle_panel",
        lambda: _two_part("SARHurdleNegBin", False, T=4),
        ("beta", "beta_zero"),
    ),
    ("sar_re_panel", lambda: _re_panel("SAR"), ("beta",)),
    ("sem_re_panel", lambda: _re_panel("SEM"), ("beta",)),
    ("dynamic_panel", _dynamic_panel, ("beta",)),
    ("sar_tobit", lambda: _tobit("SARTobit"), ("beta",)),
    ("sem_tobit", lambda: _tobit("SEMTobit"), ("beta",)),
    ("sdm_tobit", lambda: _tobit("SDMTobit"), ("beta",)),
    ("sar_flow", lambda: _gaussian_flow("SARFlow"), ("beta",)),
    ("sar_negbin_flow", lambda: _count_flow("SARNegBinFlow"), ("beta",)),
    ("zinb_flow", lambda: _count_flow("SARZINBFlow"), ("beta", "beta_zero")),
    (
        "hurdle_flow",
        lambda: _count_flow("SARHurdleNegBinFlow"),
        ("beta", "beta_zero"),
    ),
    ("multilevel", _multilevel, ("beta_0", "beta_1")),
]


@pytest.mark.parametrize(
    "factory, names", [pytest.param(f, n, id=i) for i, f, n in NUTS]
)
def test_nuts_build_places_the_full_prior(tight_prior, factory, names):
    m = factory()
    model = m._build_pymc_model()
    for name in names:
        rv = model.named_vars[name]
        k = int(rv.eval().shape[0])
        if k < 2:
            continue
        assert rv.owner.op.__class__.__name__.startswith("MvNormal"), name
        R = np.full((k, k), CORR)
        np.fill_diagonal(R, 1.0)
        np.testing.assert_allclose(rv.owner.inputs[-1].eval(), SD**2 * R, err_msg=name)
        np.testing.assert_allclose(rv.owner.inputs[-2].eval(), MU, err_msg=name)
