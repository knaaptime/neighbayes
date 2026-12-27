"""PyMC, polyagamma, JAX and nutpie are optional, and a fit that lacks one says so.

Each test runs in its own interpreter, where PyMC and polyagamma cannot be imported.
``spec1.yml`` also runs this file where neither is installed, nor JAX.
"""

import subprocess
import sys

import pytest

_SETUP = """
import sys

for name in ("pymc", "pytensor", "polyagamma"):
    sys.modules[name] = None  # the import fails and find_spec returns None

import neighbayes
from neighbayes import dgp, models

fit = dict(draws=100, tune=100, chains=2, n_jobs=1, progressbar=False, random_seed=0)


def build(name, **kwargs):
    data = getattr(dgp, simulators[name])(n_side=6, seed=0)
    return getattr(models, name)(y=data["y"], X=data["X"], W=data.get("W_graph"), **kwargs)


negbin = dgp.simulate_sar_negbin(n_side=6, seed=0)
panel = dict(y=negbin["y"], X=negbin["X"], W=dgp.simulate_sar(n_side=3)["W_graph"])
panel |= dict(N=9, T=4)
flows = dgp.simulate_sar_negbin_flow(n=9, seed=0)
flow = dict(y=flows["y_vec"], X=flows["X"], W=flows["G"])
simulators = {
    "OLS": "simulate_ols",
    "SAR": "simulate_sar",
    "SEM": "simulate_sem",
    "SARLogit": "simulate_sar_logit",
    "SARNegBin": "simulate_sar_negbin",
    "SARZINB": "simulate_sar_zinb",
}
"""


def _run(script):
    result = subprocess.run(
        [sys.executable, "-c", _SETUP + script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_gaussian_models_fit_and_are_compared():
    """Impacts, LM tests and bridge sampling included: none builds a PyMC graph."""
    _run("""
from neighbayes.diagnostics import bayes_factor_compare_models

sar, sem = build("SAR"), build("SEM")
for model in (sar, sem):
    model.fit(**fit)
    model.summary()
    model.impacts()
    model.spatial_diagnostics()
bayes_factor_compare_models({"sar": sar, "sem": sem})
""")


@pytest.mark.parametrize("name", ["SARLogit", "SARNegBin", "SARZINB"])
def test_a_discrete_model_fits(name):
    _run(f"""
model = build("{name}")
model.fit(**fit)
model.summary()
model.impacts()
""")


def _error(fit):
    """The message of the ``ImportError`` that ``fit`` raises."""
    return _run(f"""
try:
    {fit}
except ImportError as err:
    print(err)
""")


@pytest.mark.parametrize(
    "fit",
    [
        'build("OLS").fit()',
        'build("SAR").fit(sampler="nuts")',
        'm = build("SAR"); m.fit(**fit); m.pymc_model',
    ],
)
def test_a_pymc_model_says_what_to_install(fit):
    assert "pip install 'neighbayes[nuts]'" in _error(fit)


@pytest.mark.parametrize(
    "fit",
    [
        "models.NegBin(**panel).fit(**fit)",
        "models.ZINB(**panel).fit(**fit)",
        "models.HurdleNegBin(**panel).fit(**fit)",
        "models.NegBinFlow(**flow).fit(**fit)",
        "models.SARNegBinFlow(**flow).fit(backend='numpy', **fit)",
        "models.SARZINBFlow(separable=True, **flow).fit(backend='numpy', **fit)",
        "models.SARHurdleNegBinFlow(separable=True, **flow).fit(backend='numpy', **fit)",
    ],
)
def test_a_polya_gamma_fit_says_what_to_install(fit):
    """Before any chain starts, so the message is not a worker's traceback."""
    assert "pip install 'neighbayes[polyagamma]'" in _error(fit)


@pytest.mark.parametrize(
    ("missing", "backend", "extras"),
    [
        ("augax", "jax", "jax"),
        ("numpyro", "numpyro", "nuts,jax"),
        ("blackjax", "blackjax", "nuts,jax"),
        ("nutpie", "nutpie", "nuts,nutpie"),
    ],
)
def test_a_missing_backend_says_what_to_install(missing, backend, extras):
    sampler = "gibbs" if backend == "jax" else "nuts"
    message = _error(
        f"sys.modules[{missing!r}] = None; "
        f"build('SAR').fit(sampler={sampler!r}, backend={backend!r})"
    )
    assert missing in message
    assert f"pip install 'neighbayes[{extras}]'" in message


def test_the_compile_cache_skips_a_missing_library(tmp_path):
    _run(f"assert neighbayes.config.enable_compile_cache({str(tmp_path)!r}).is_dir()")
