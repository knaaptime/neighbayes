"""The count models' offset: a known term added to the log mean outside the filter.

``log mu = offset + eta``, ``eta`` the model's linear predictor, so an exposure
(population at risk, say) enters as its logarithm.  The checks: the argument is
validated; the NUTS likelihood is the negative binomial at that mean; Gibbs and
NUTS agree for every form NUTS fits; and a constant offset in the latent SAR is
the intercept shift that sits outside the filter, ``c (1 - rho)`` for a
row-standardized ``W``, not the shift ``c`` it would be inside it.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy import stats

from neighbayes.dgp import (
    simulate_sar_hurdle_negbin,
    simulate_sar_negbin,
    simulate_sar_zinb,
    simulate_sem_negbin,
)
from neighbayes.models import SARZINB, NegBin, SARHurdleNegBin, SARNegBin, SEMNegBin


def _exposure(seed, lo=0.2, hi=20.0, n=225):
    """A log exposure spanning ``lo`` to ``hi``."""
    return np.random.default_rng(seed + 100).uniform(np.log(lo), np.log(hi), size=n)


def _offset_data(seed=4, latent=False):
    """SAR NB counts at an exposure spanning 0.2-20, drawn by the simulator."""
    d = simulate_sar_negbin(
        n_side=15, rho=0.4, alpha=3.0, seed=seed, latent=latent, offset=_exposure(seed)
    )
    return d["y"], d["X"], d["W_graph"], d["offset"]


def _latent_plain(process="sar", seed=4, par=0.6):
    """Latent SAR or SEM NB counts with no exposure."""
    if process == "sar":
        d = simulate_sar_negbin(n_side=15, rho=par, alpha=3.0, seed=seed)
    else:
        d = simulate_sem_negbin(n_side=15, lam=par, alpha=3.0, seed=seed)
    return d["y"], d["X"], d["W_graph"]


_FIT = dict(draws=800, tune=800, chains=2, random_seed=1, progressbar=False)


def _agree(a, b, names, frac=0.5):
    """Posterior means of ``names`` within ``frac`` posterior sd of each other."""
    for name in names:
        va, vb = a.posterior[name].values, b.posterior[name].values
        va = va.reshape(va.shape[0] * va.shape[1], -1)
        vb = vb.reshape(vb.shape[0] * vb.shape[1], -1)
        sd = va.std(axis=0)
        gap = np.abs(va.mean(axis=0) - vb.mean(axis=0))
        assert np.all(gap < frac * sd), f"{name}: gap {gap} sd {sd}"


def test_offset_is_validated_and_in_the_signature():
    y, X, W, o = _offset_data()
    for cls in (NegBin, SARNegBin, SEMNegBin, SARZINB, SARHurdleNegBin):
        assert "offset" in inspect.signature(cls).parameters, cls.__name__
    with pytest.raises(ValueError, match="offset has"):
        SARNegBin(y=y, X=X, W=W, offset=o[:-1])
    bad = o.copy()
    bad[0] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        SARNegBin(y=y, X=X, W=W, offset=bad)
    assert SARNegBin(y=y, X=X, W=W)._offset is None


@pytest.mark.parametrize("latent", [False, True])
def test_simulators_put_the_offset_outside_the_filter(latent):
    """Same seed, with and without an offset: the predictor is unchanged and the
    mean scales by the exposure; the zero parts take none."""
    o = _exposure(4)
    kw = dict(n_side=15, rho=0.4, alpha=3.0, seed=4, latent=latent)
    plain, exposed = simulate_sar_negbin(**kw), simulate_sar_negbin(**kw, offset=o)
    np.testing.assert_allclose(exposed["mu"], plain["mu"] * np.exp(o), rtol=1e-12)
    np.testing.assert_array_equal(exposed["offset"], o)
    assert "offset" not in plain
    sem = simulate_sem_negbin(n_side=15, lam=0.4, seed=4, offset=o)
    np.testing.assert_allclose(sem["mu"], np.exp(sem["eta_true"] + o), rtol=1e-12)
    for sim in (simulate_sar_zinb, simulate_sar_hurdle_negbin):
        a, b = sim(**kw), sim(**kw, offset=o)
        np.testing.assert_allclose(a["eta_cnt"], b["eta_cnt"])
        np.testing.assert_allclose(a["eta_zero"], b["eta_zero"])
        assert b["y"][b["d"] == 1].mean() > a["y"][a["d"] == 1].mean()


def test_simulators_check_the_offset_and_take_one_for_a_panel():
    with pytest.raises(ValueError, match="offset has"):
        simulate_sar_negbin(n_side=5, offset=np.zeros(24))
    N, T = 25, 3
    o = _exposure(1, n=N * T)
    kw = dict(n_side=5, T=T, rho=0.4, seed=2, latent=False)
    plain, exposed = simulate_sar_negbin(**kw), simulate_sar_negbin(**kw, offset=o)
    np.testing.assert_array_equal(exposed["offset"], o)
    # The first period shares the draws (NB draws then consume the stream unevenly).
    np.testing.assert_allclose(exposed["mu"][:N], plain["mu"][:N] * np.exp(o[:N]))


def _panel_data(latent=False, seed=3, N=100, T=4):
    d = simulate_sar_negbin(
        n_side=int(np.sqrt(N)), T=T, rho=0.4, alpha=3.0, seed=seed, latent=latent,
        offset=_exposure(seed, 0.2, 10.0, n=N * T),
    )  # fmt: skip
    return d, N, T


def test_panel_offset_follows_the_formula_sort():
    """A formula panel's rows are sorted by period, and an offset column or array with them."""
    pd = pytest.importorskip("pandas")
    d, N, T = _panel_data(N=25, T=3)
    df = pd.DataFrame(
        {
            "y": d["y"],
            "x1": d["X"][:, 1],
            "unit": np.tile(np.arange(N), T),
            "time": np.repeat(np.arange(T), N),
            "lo": d["offset"],
        }
    )
    df = df.sort_values("time", ascending=False, kind="stable").reset_index(drop=True)
    kw = dict(data=df, W=d["W_graph"], unit_col="unit", time_col="time", latent=False)
    for offset in ("lo", df["lo"].to_numpy()):
        m = SARNegBin("y ~ x1", offset=offset, **kw)
        np.testing.assert_allclose(m._y, d["y"])
        np.testing.assert_allclose(m._offset, d["offset"])


def test_panel_nuts_likelihood_is_the_nb_at_the_offset_mean():
    import scipy.sparse as sp

    d, N, T = _panel_data(N=25, T=3)
    m = SARNegBin(
        y=d["y"], X=d["X"], W=d["W_graph"], N=N, T=T, latent=False, offset=d["offset"]
    )
    model = m._build_pymc_model()
    beta, alpha, rho = np.array([0.3, 0.5]), 2.5, 0.35
    point = model.initial_point()
    point["beta"] = beta
    point["alpha_log__"] = np.log(alpha)
    lo, hi = m._logdet_bounds.rho_min, m._logdet_bounds.rho_max
    point["rho_interval__"] = np.log((rho - lo) / (hi - rho))
    A = sp.eye(N, format="csc") - rho * m._W_sparse
    eta = np.concatenate(
        [sp.linalg.spsolve(A, (d["X"] @ beta)[t * N : (t + 1) * N]) for t in range(T)]
    )
    mu = np.exp(d["offset"] + eta)
    expected = stats.nbinom.logpmf(d["y"], alpha, alpha / (alpha + mu)).sum()
    got = model.compile_fn(model.observedlogp)(point)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_latent_panel_offset_reaches_the_fitted_counts():
    d, N, T = _panel_data(latent=True, seed=4)
    m = SARNegBin(y=d["y"], X=d["X"], W=d["W_graph"], N=N, T=T, offset=d["offset"])
    post = m.fit(**_FIT).posterior
    assert abs(float(post["beta"].values[..., 1].mean()) - 0.6) < 0.15
    assert 0.8 < m._fitted_mean_from_posterior().mean() / d["y"].mean() < 1.25
    assert (
        0.8
        < m.posterior_predictive(n_draws=50, random_seed=0).mean() / d["y"].mean()
        < 1.25
    )


@pytest.mark.slow
def test_count_panel_gibbs_and_nuts_agree_with_an_offset():
    d, N, T = _panel_data()
    kw = dict(
        y=d["y"], X=d["X"], W=d["W_graph"], N=N, T=T, latent=False, offset=d["offset"]
    )
    gibbs = SARNegBin(**kw).fit(**_FIT)
    nuts = SARNegBin(**kw).fit(sampler="nuts", **_FIT)
    _agree(gibbs, nuts, ["rho", "beta", "alpha"])


@pytest.mark.slow
@pytest.mark.parametrize("cls", [SARZINB, SARHurdleNegBin])
def test_two_part_panel_gibbs_and_nuts_agree_with_an_offset(cls):
    sim = simulate_sar_zinb if cls is SARZINB else simulate_sar_hurdle_negbin
    N, T = 100, 4
    d = sim(
        n_side=10, T=T, rho=0.3, alpha=3.0, seed=5, latent=False,
        offset=_exposure(5, 0.07, 3.7, n=N * T),
    )  # fmt: skip
    kw = dict(
        y=d["y"], X=d["X"], X_zero=d["X_zero"], W=d["W_graph"], N=N, T=T,
        latent=False, offset=d["offset"],
    )  # fmt: skip
    gibbs = cls(**kw).fit(**_FIT)
    nuts = cls(**kw).fit(sampler="nuts", **_FIT)
    _agree(gibbs, nuts, ["rho", "beta", "alpha"])


@pytest.mark.parametrize("cls", [NegBin, SARNegBin])
def test_nuts_likelihood_is_the_nb_at_the_offset_mean(cls):
    """The PyMC model's log density is the NB log-pmf at ``mu = e^(o + eta)``."""
    import scipy.sparse as sp

    y, X, W, o = _offset_data()
    kw = {} if cls is NegBin else {"latent": False}
    m = cls(y=y, X=X, W=W, offset=o, **kw)
    model = m._build_pymc_model()
    beta, alpha, rho = np.array([0.3, 0.5]), 2.5, 0.35
    point = model.initial_point()
    point["beta"] = beta
    point["alpha_log__"] = np.log(alpha)
    eta = X @ beta
    if "rho" in model.named_vars:
        lo, hi = m._logdet_bounds.rho_min, m._logdet_bounds.rho_max
        point["rho_interval__"] = np.log((rho - lo) / (hi - rho))
        A = sp.eye(len(y), format="csc") - rho * m._W_sparse
        eta = sp.linalg.spsolve(A, eta)
    mu = np.exp(o + eta)
    expected = stats.nbinom.logpmf(y, alpha, alpha / (alpha + mu)).sum()
    got = model.compile_fn(model.observedlogp)(point)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_reduced_gibbs_and_nuts_agree_with_an_offset():
    y, X, W, o = _offset_data()
    gibbs = SARNegBin(y=y, X=X, W=W, latent=False, offset=o).fit(**_FIT)
    nuts = SARNegBin(y=y, X=X, W=W, latent=False, offset=o).fit(sampler="nuts", **_FIT)
    _agree(gibbs, nuts, ["rho", "beta", "alpha"])


@pytest.mark.requires_jax
def test_reduced_backends_agree_with_an_offset():
    y, X, W, o = _offset_data()
    numpy = SARNegBin(y=y, X=X, W=W, latent=False, offset=o).fit(**_FIT)
    jax = SARNegBin(y=y, X=X, W=W, latent=False, offset=o).fit(backend="jax", **_FIT)
    _agree(numpy, jax, ["rho", "beta", "alpha"])


@pytest.mark.parametrize("cls", [SARZINB, SARHurdleNegBin])
def test_two_part_reduced_gibbs_and_nuts_agree_with_an_offset(cls):
    sim = simulate_sar_zinb if cls is SARZINB else simulate_sar_hurdle_negbin
    d = sim(
        n_side=15, rho=0.3, alpha=3.0, seed=8, latent=False,
        offset=_exposure(8, 0.2, 5.0),
    )  # fmt: skip
    kw = dict(
        y=d["y"], X=d["X"], W=d["W_graph"], X_zero=d["X_zero"], latent=False,
        offset=d["offset"],
    )  # fmt: skip
    gibbs = cls(**kw).fit(**_FIT)
    nuts = cls(**kw).fit(sampler="nuts", **_FIT)
    _agree(gibbs, nuts, ["rho", "beta", "alpha"])


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("jax", marks=pytest.mark.requires_jax)]
)
def test_latent_sar_offset_sits_outside_the_filter(backend):
    """A constant offset ``c`` is the intercept shift ``c (1 - rho)``.

    With ``W`` row-standardized, ``c + S(rho)(X beta + eps)`` equals
    ``S(rho)(X beta' + eps)`` with ``beta'_0 = beta_0 + c (1 - rho)``, so the
    offset fit's ``beta_0 + c (1 - rho)`` has the plain fit's ``beta_0``
    posterior.  An offset inside the filter would shift ``beta_0`` by ``c``.
    """
    y, X, W = _latent_plain("sar")
    c = 3.0
    kw = dict(_FIT, backend=backend)
    plain = SARNegBin(y=y, X=X, W=W).fit(**kw).posterior
    shifted = SARNegBin(y=y, X=X, W=W, offset=np.full(y.size, c)).fit(**kw).posterior
    b0 = plain["beta"].values[..., 0].reshape(-1)
    rho = shifted["rho"].values.reshape(-1)
    b0_shift = shifted["beta"].values[..., 0].reshape(-1) + c * (1.0 - rho)
    sd = b0.std()
    assert abs(b0.mean() - b0_shift.mean()) < 0.5 * sd
    # Inside the filter the gap would be c * rho, many posterior sd here.
    assert c * float(rho.mean()) > 2.0 * sd
    for name in ("rho", "alpha"):
        a, b = plain[name].values.reshape(-1), shifted[name].values.reshape(-1)
        assert abs(a.mean() - b.mean()) < 0.5 * a.std(), name


def test_latent_sem_constant_offset_is_an_intercept_shift():
    y, X, W = _latent_plain("sem", seed=12, par=0.5)
    c = 3.0
    plain = SEMNegBin(y=y, X=X, W=W).fit(**_FIT).posterior
    shifted = SEMNegBin(y=y, X=X, W=W, offset=np.full(y.size, c)).fit(**_FIT).posterior
    b0 = plain["beta"].values[..., 0].reshape(-1)
    b0_shift = shifted["beta"].values[..., 0].reshape(-1) + c
    assert abs(b0.mean() - b0_shift.mean()) < 0.5 * b0.std()
    for name in ("lam", "alpha"):
        a, b = plain[name].values.reshape(-1), shifted[name].values.reshape(-1)
        assert abs(a.mean() - b.mean()) < 0.5 * a.std(), name


def test_latent_offset_reaches_the_fitted_counts_and_the_log_likelihood():
    """Fitted means, predictive draws and the stored log-likelihood carry the offset."""
    y, X, W, o = _offset_data(latent=True)
    m = SARNegBin(y=y, X=X, W=W, offset=o)
    idata = m.fit(idata_kwargs={"log_likelihood": True}, **_FIT)
    ratio = m._fitted_mean_from_posterior().mean() / y.mean()
    assert 0.8 < ratio < 1.25
    pp = m.posterior_predictive(n_draws=100, random_seed=0)
    assert 0.8 < pp.mean() / y.mean() < 1.25
    ll = idata.log_likelihood["obs"].values
    assert np.all(np.isfinite(ll))
    # Without the offset the same draws would put the counts far off their means.
    m._offset = None
    assert m._fitted_mean_from_posterior().mean() / y.mean() < 0.5


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------


def _flow_data(n=10, seed=5):
    from neighbayes.dgp import simulate_sar_negbin_flow

    o = _exposure(seed, 0.3, 5.0, n=n * n)
    d = simulate_sar_negbin_flow(
        n=n, rho_d=0.3, rho_o=0.2, rho_w=-0.06, alpha=3.0, seed=seed, offset=o
    )
    return d, n


def test_flow_offset_is_checked_and_shaped_like_y():
    from neighbayes.models import NegBinFlow, SARNegBinFlow, SARPoissonFlow

    for cls in (NegBinFlow, SARNegBinFlow, SARPoissonFlow):
        assert "offset" in inspect.signature(cls).parameters, cls.__name__
    d, n = _flow_data()
    kw = dict(
        y=d["y_mat"], X=d["X"], W=d["G"], col_names=d["col_names"], separable=True
    )
    m = SARNegBinFlow(offset=d["offset"].reshape(n, n), **kw)
    np.testing.assert_allclose(m._offset, d["offset"])
    with pytest.raises(ValueError, match="offset must have shape"):
        SARNegBinFlow(offset=d["offset"][:-1], **kw)


def test_flow_simulator_scales_the_mean_by_the_exposure():
    from neighbayes.dgp import simulate_sar_negbin_flow

    d, n = _flow_data()
    plain = simulate_sar_negbin_flow(
        n=n, rho_d=0.3, rho_o=0.2, rho_w=-0.06, alpha=3.0, seed=5
    )
    np.testing.assert_allclose(
        d["lambda_vec"], plain["lambda_vec"] * np.exp(d["offset"])
    )
    np.testing.assert_allclose(d["eta_vec"], plain["eta_vec"])


def test_flow_nuts_likelihood_is_the_nb_at_the_offset_mean():
    from neighbayes.models import SARNegBinFlow

    d, n = _flow_data()
    m = SARNegBinFlow(
        y=d["y_vec"], X=d["X"], W=d["G"], col_names=d["col_names"], separable=True,
        offset=d["offset"],
    )  # fmt: skip
    model = m._build_pymc_model()
    k = d["X"].shape[1]
    beta = np.linspace(-0.2, 0.4, k)
    rho_d, rho_o, alpha = 0.25, 0.15, 2.5
    point = model.initial_point()
    point["beta"] = beta
    point["alpha_log__"] = np.log(alpha)
    lo, hi = m.priors.get("rho_lower", -0.999), m.priors.get("rho_upper", 0.999)
    for name, v in (("rho_d", rho_d), ("rho_o", rho_o)):
        point[f"{name}_interval__"] = np.log((v - lo) / (hi - v))
    eta = m._eta_reduced({"rho_d": rho_d, "rho_o": rho_o}, beta)
    mu = np.exp(d["offset"] + eta)
    expected = stats.nbinom.logpmf(d["y_vec"], alpha, alpha / (alpha + mu)).sum()
    got = model.compile_fn(model.observedlogp)(point)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_poisson_flow_dispersion_sees_the_offset():
    """The dispersion check is near 1 with the offset; it would not be without."""
    from neighbayes.dgp import simulate_sar_poisson_flow
    from neighbayes.models import SARPoissonFlow

    n = 10
    o = _exposure(6, 0.3, 5.0, n=n * n)
    d = simulate_sar_poisson_flow(n=n, seed=6, offset=o)
    m = SARPoissonFlow(
        y=d["y_vec"], X=d["X"], W=d["G"], col_names=d["col_names"], separable=True,
        offset=d["offset"],
    )  # fmt: skip
    idata = m.fit(**_FIT)
    assert 0.6 < idata.attrs["pearson_dispersion"] < 1.6
    assert (
        m.posterior_predictive(n_draws=20, random_seed=0).mean()
        > 0.6 * d["y_vec"].mean()
    )


@pytest.mark.requires_jax
def test_flow_exact_backends_agree_with_an_offset():
    from neighbayes.models import SARNegBinFlow

    d, n = _flow_data(n=12)
    kw = dict(
        y=d["y_vec"], X=d["X"], W=d["G"], col_names=d["col_names"], separable=True,
        offset=d["offset"],
    )  # fmt: skip
    fit = dict(_FIT, draws=1000, tune=1000)
    numpy = SARNegBinFlow(**kw).fit(**fit)
    jax = SARNegBinFlow(**kw).fit(backend="jax", **fit)
    _agree(numpy, jax, ["rho_d", "rho_o", "alpha"])


@pytest.mark.slow
@pytest.mark.parametrize("family", ["negbin", "zinb", "hurdle"])
def test_flow_gibbs_and_nuts_agree_with_an_offset(family):
    from neighbayes.dgp import simulate_sar_hurdle_negbin_flow, simulate_sar_zinb_flow
    from neighbayes.models import SARHurdleNegBinFlow, SARNegBinFlow, SARZINBFlow

    n = 16
    o = _exposure(7, 0.3, 5.0, n=n * n)
    if family == "negbin":
        d, _ = _flow_data(n=n, seed=7)
        cls, y = SARNegBinFlow, d["y_vec"]
    else:
        sim = (
            simulate_sar_zinb_flow
            if family == "zinb"
            else simulate_sar_hurdle_negbin_flow
        )
        cls = SARZINBFlow if family == "zinb" else SARHurdleNegBinFlow
        d = sim(n=n, seed=7, separable=True, offset=o)
        y = d["y"]
    kw = dict(
        y=y, X=d["X"], W=d["G"], col_names=d["col_names"], separable=True,
        offset=d["offset"],
    )  # fmt: skip
    fit = dict(_FIT, draws=1500, tune=1500)
    gibbs = cls(**kw).fit(**fit)
    nuts = cls(**kw).fit(sampler="nuts", **fit)
    _agree(gibbs, nuts, ["rho_d", "rho_o", "alpha"])
