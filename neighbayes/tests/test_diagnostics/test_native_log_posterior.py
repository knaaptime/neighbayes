"""Equivalence pins for the PyMC-free bridge-sampling log-posterior.

:func:`~neighbayes.diagnostics._native_log_posterior.native_log_posterior`
replaces a compiled PyTensor graph with closed-form algebra, so it has to
reproduce :func:`~neighbayes.diagnostics.bayesfactor.compile_log_posterior`
*absolutely*, not up to a constant: Bayes factors compare marginal likelihoods
across models, so any offset survives into the comparison.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats
from scipy.special import logsumexp

from neighbayes.diagnostics._native_log_posterior import native_log_posterior
from neighbayes.diagnostics.bayesfactor import compile_log_posterior
from neighbayes.models.cross_section.ols import OLS
from neighbayes.models.cross_section.sar import SAR
from neighbayes.models.cross_section.sdem import SDEM
from neighbayes.models.cross_section.sdm import SDM
from neighbayes.models.cross_section.sem import SEM
from neighbayes.models.cross_section.slx import SLX
from neighbayes.tests.helpers import make_rook_W


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    W = sp.csr_matrix(make_rook_W(5).astype(float))
    n = W.shape[0]
    X = rng.normal(size=(n, 2))
    y = sp.linalg.spsolve(
        sp.eye(n, format="csc") - 0.5 * W,
        1.0 + 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.5, size=n),
    )
    return y, X, W


def _fit(cls, data, **kwargs):
    y, X, W = data
    ctor = dict(y=y, X=X, **kwargs)
    if cls is not OLS:
        ctor["W"] = W
    model = cls(**ctor)
    sampler = "nuts" if kwargs.get("robust") or cls is OLS else "gibbs"
    model.fit(
        draws=120, tune=80, chains=2, sampler=sampler, progressbar=False, random_seed=1
    )
    return model


@pytest.mark.parametrize("cls", [SAR, SDM, SEM, SDEM])
class TestMatchesPyMC:
    def test_parameter_names_and_order_match(self, cls, data):
        """A different order would make the bridge estimator read blocks
        transposed, silently."""
        model = _fit(cls, data)
        _, pymc_names, pymc_info, _ = compile_log_posterior(model.pymc_model)
        _, native_names, native_info, _ = native_log_posterior(model)
        assert native_names == pymc_names
        assert native_info == pymc_info

    def test_unconstrained_draws_match(self, cls, data):
        model = _fit(cls, data)
        _, _, _, pymc_to_u = compile_log_posterior(model.pymc_model)
        _, _, _, native_to_u = native_log_posterior(model)
        post = model.inference_data.posterior
        assert np.allclose(native_to_u(post), pymc_to_u(post), rtol=0, atol=1e-12)

    def test_log_posterior_matches_absolutely(self, cls, data):
        """Machine precision, not "up to a constant" — constants matter here."""
        model = _fit(cls, data)
        pymc_fn, _, _, pymc_to_u = compile_log_posterior(model.pymc_model)
        native_fn, _, _, _ = native_log_posterior(model)
        theta = pymc_to_u(model.inference_data.posterior)[:60]
        diff = np.array([native_fn(t) - pymc_fn(t) for t in theta])
        assert np.abs(diff).max() < 1e-9


@pytest.mark.parametrize("cls", [SAR, SEM])
def test_robust_matches_within_gammaln_accuracy(cls, data):
    """Student-t agrees to ~6e-10 per observation.

    The residual is not in the algebra: it is ``scipy.special.gammaln`` versus
    PyTensor's log-gamma at the same arguments, with scipy's being the more
    accurate.  It appears as a constant offset, so it moves a log marginal
    likelihood by ``n * 6e-10`` — far below bridge sampling's Monte-Carlo error.
    """
    model = _fit(cls, data, robust=True)
    pymc_fn, _, _, pymc_to_u = compile_log_posterior(model.pymc_model)
    native_fn, _, _, _ = native_log_posterior(model)
    theta = pymc_to_u(model.inference_data.posterior)[:60]
    diff = np.array([native_fn(t) - pymc_fn(t) for t in theta])
    n = model._y.shape[0]
    assert np.abs(diff).max() < n * 1e-8
    # Constant offset, so it cancels in any ratio of posterior densities.
    assert diff.std() < 1e-12


def test_unsupported_family_returns_none():
    """``None`` means "no closed form here", so callers fall back to PyMC
    rather than treating it as a failure."""

    class NotAGaussianModel:
        pass

    assert native_log_posterior(NotAGaussianModel()) is None


def test_bridge_uses_native_path_without_building_a_pymc_graph(data):
    """The point of the exercise: a Gibbs fit must not need a PyTensor graph."""
    from neighbayes.diagnostics.bayesfactor import bayes_factor_compare_models

    models = [_fit(cls, data) for cls in (SAR, SEM)]
    assert all(m._pymc_model is None for m in models)

    bayes_factor_compare_models(models, model_labels=["SAR", "SEM"], method="bridge")

    assert all(m._pymc_model is None for m in models), (
        "bridge sampling built a PyMC graph; the native log-posterior was bypassed"
    )


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

N_UNITS, N_PERIODS = 25, 3


@pytest.fixture(scope="module")
def panel_data():
    rng = np.random.default_rng(3)
    W = sp.csr_matrix(make_rook_W(5).astype(float))
    W = sp.csr_matrix(sp.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W)
    n = N_UNITS * N_PERIODS
    X = rng.normal(size=(n, 2))
    alpha = np.tile(rng.normal(scale=0.7, size=N_UNITS), N_PERIODS)
    mean = 1.0 + 2.0 * X[:, 0] - X[:, 1] + alpha + rng.normal(scale=0.5, size=n)
    W_T = sp.kron(sp.identity(N_PERIODS), W, format="csc")
    y = sp.linalg.spsolve(sp.identity(n, format="csc") - 0.3 * W_T, mean)
    return y, X, W


def _fit_panel(cls, panel_data, draws=120, **kwargs):
    y, X, W = panel_data
    model = cls(y=y, X=X, W=W, N=N_UNITS, T=N_PERIODS, **kwargs)
    model.fit(
        draws=draws,
        tune=200,
        chains=4,
        progressbar=False,
        random_seed=1,
    )
    return model


@pytest.mark.parametrize(
    "cls, effects",
    [
        (SAR, dict(unit_effects="fixed")),
        (SAR, dict(time_effects=True)),
        (SAR, dict(unit_effects="fixed", time_effects=True)),
        (SEM, dict(unit_effects="fixed")),
        (SEM, dict(unit_effects="fixed", time_effects=True)),
        (SDM, dict(unit_effects="fixed", time_effects=True)),
        (OLS, dict(unit_effects="fixed")),
    ],
)
def test_fixed_effects_match_pymc_absolutely(cls, effects, panel_data):
    """The degrees-of-freedom and time-effects terms vary with the parameters,
    so missing them would not cancel in a Bayes factor."""
    model = _fit_panel(cls, panel_data, **effects)
    pymc_fn, _, _, pymc_to_u = compile_log_posterior(model._build_pymc_model())
    native_fn, _, _, _ = native_log_posterior(model)
    theta = pymc_to_u(model.inference_data.posterior)[:60]
    diff = np.array([native_fn(t) - pymc_fn(t) for t in theta])
    assert np.abs(diff).max() < 1e-8


def test_dynamic_panel_takes_the_pymc_route(panel_data):
    """The native density has no time lag, so it must not claim this model."""
    from neighbayes.diagnostics.bayesfactor import bayes_factor_compare_models

    model = _fit_panel(SAR, panel_data, dynamic=True)
    assert native_log_posterior(model) is None
    bf = bayes_factor_compare_models(
        {"a": model, "b": model}, method="bridge", log=True, random_state=0
    )
    assert np.isfinite(bf.loc["a", "b"])


def _dense_log_joint(model, at):
    """``log p(y, log sigma^2, log sd | r, l)`` from an ``NT x NT`` covariance.

    ``at`` holds the outcome's parameter, the effects' own, ``sigma^2`` and the
    effects' sd.  The coefficients, any period effects and the unit effects are
    integrated out by adding their prior covariances to the disturbances'.
    """
    r, l, s2, sd = at
    N, T, eye = model._N, model._T, np.eye(model._N)
    W = model._W_sparse.toarray()
    Z, pv = model._random_block()
    C = np.linalg.inv(eye - l * W)
    V = np.kron(np.ones((T, T)), sd**2 * C @ C.T) + Z @ pv.beta_cov @ Z.T
    y, out = model._y, 0.0
    if model._jacobian_param == "lam":
        B = np.kron(np.eye(T), np.linalg.inv(eye - r * W))
        V = V + s2 * B @ B.T  # the covariance carries the determinant
    else:
        V = V + s2 * np.eye(N * T)
    if model._jacobian_param == "rho":
        y = y - r * model._Wy
        out += T * np.linalg.slogdet(eye - r * W)[1]
        out -= model._jacobian_shift * np.log1p(-r)
    out += stats.multivariate_normal(Z @ pv.beta_mu, V).logpdf(y)
    out += stats.invgamma(pv.sigma2_alpha, scale=pv.sigma2_beta).logpdf(s2)
    out += stats.halfcauchy(scale=pv.unit_effect_sd_scale).logpdf(sd)
    return out + np.log(s2) + np.log(sd)


@pytest.mark.parametrize(
    "effects",
    [{"unit_effects": "random"}, {"unit_effects": "double", "time_effects": True}],
    ids=["random", "double"],
)
@pytest.mark.parametrize("cls", [OLS, SLX, SAR, SEM, SDM, SDEM])
def test_random_effects_density_matches_a_dense_gaussian(cls, effects, panel_data):
    """Integrating the effects out must leave the exact marginal density."""
    y, X, W = panel_data
    model = cls(y=y, X=X, W=W, N=N_UNITS, T=N_PERIODS, **effects)
    fn, names, info, _ = native_log_posterior(model)
    param = model._jacobian_param
    expected_names = [
        *([f"{param}_interval__"] if param else []),
        "sigma2_log__",
        *(
            ["unit_effect_lam_interval__"]
            if effects["unit_effects"] != "random"
            else []
        ),
        "unit_effect_sd_log__",
    ]
    assert names == expected_names
    assert sum(info["sizes"].values()) == len(names)

    rng = np.random.default_rng(3)
    for _ in range(4):
        theta = rng.normal(scale=0.7, size=len(names))
        at, expected = dict(zip(names, theta, strict=True)), 0.0
        spatial = []
        for name in (f"{param}_interval__", "unit_effect_lam_interval__"):
            u = at.get(name)
            spatial.append(0.0 if u is None else 2.0 / (1.0 + np.exp(-u)) - 1.0)
            if u is not None:
                # Uniform(-1, 1) on the interval transform, and the Jacobian.
                expected += np.log(0.5) + np.log(2.0 * np.exp(u) / (1 + np.exp(u)) ** 2)
        scales = np.exp([at["sigma2_log__"], at["unit_effect_sd_log__"]])
        expected += _dense_log_joint(model, (*spatial, *scales))
        assert fn(theta) == pytest.approx(expected, abs=1e-7)


def test_random_effects_draws_map_to_the_density_s_scale(panel_data):
    """``to_unconstrained`` returns the draws in the density's order and scale."""
    model = _fit_panel(SAR, panel_data, unit_effects="spatial")
    _, names, _, to_u = native_log_posterior(model)
    post = model.inference_data.posterior
    u = dict(zip(names, to_u(post).T, strict=True))
    for name in ("rho", "unit_effect_lam"):
        back = 2.0 / (1.0 + np.exp(-u[f"{name}_interval__"])) - 1.0
        np.testing.assert_allclose(back, post[name].values.ravel())
    np.testing.assert_allclose(
        np.exp(0.5 * u["sigma2_log__"]), post["sigma"].values.ravel()
    )
    np.testing.assert_allclose(
        np.exp(u["unit_effect_sd_log__"]), post["unit_effect_sd"].values.ravel()
    )


def test_random_effects_with_student_t_errors_refuse_clearly(panel_data):
    y, X, W = panel_data
    model = SAR(
        y=y, X=X, W=W, N=N_UNITS, T=N_PERIODS, unit_effects="random", robust=True
    )
    with pytest.raises(NotImplementedError, match="closed form"):
        native_log_posterior(model)


def _exact_random_effects_logml(model, m=14, width=8.0):
    """log p(y) by quadrature over the spatial parameter, sigma and the effects' sd.

    Slow by design: it is the reference, and it knows nothing of the native
    density's algebra.
    """
    post = model.inference_data.posterior
    x, w = np.polynomial.legendre.leggauss(m)

    def grid(draws, lower):
        lo = max(draws.mean() - width * draws.std(), lower)
        hi = draws.mean() + width * draws.std()
        return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), np.log(0.5 * (hi - lo) * w)

    values, log_wv = grid(post[model._jacobian_param].values.ravel(), -0.999)
    s2s, log_ws = grid(2.0 * np.log(post["sigma"].values.ravel()), -np.inf)
    sds, log_wd = grid(np.log(post["unit_effect_sd"].values.ravel()), -np.inf)
    terms = [
        _dense_log_joint(model, (r, 0.0, np.exp(s), np.exp(d)))
        + np.log(0.5)
        + lwv
        + lws
        + lwd
        for r, lwv in zip(values, log_wv, strict=True)
        for s, lws in zip(s2s, log_ws, strict=True)
        for d, lwd in zip(sds, log_wd, strict=True)
    ]
    return float(logsumexp(terms))


@pytest.mark.parametrize("cls", [SAR, SEM])
def test_bridge_recovers_the_exact_marginal_likelihood(cls, panel_data):
    """Tolerance 0.25: bridge's proposal fits log sigma_alpha's tail imperfectly,
    which moved the full-size estimates by up to 0.14 and exceeds its reported
    MCSE.  A shared offset of that size is immaterial to any Bayes factor."""
    from neighbayes.diagnostics.bayesfactor import bayes_factor_compare_models

    model = _fit_panel(cls, panel_data, draws=5000, unit_effects="random")
    _, diagnostics = bayes_factor_compare_models(
        {"a": model, "b": model},
        method="bridge",
        return_diagnostics=True,
        log=True,
        random_state=0,
    )
    assert diagnostics["a"]["logml"] == pytest.approx(
        _exact_random_effects_logml(model), abs=0.25
    )
    assert model._pymc_model is None
