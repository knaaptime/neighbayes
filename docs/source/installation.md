# Installation

Currently, neighbayes supports Python >= [3.12]. Please make sure that you are operating in a Python 3 environment.

## Installing a released version

`neighbayes` is on PyPI. It needs [scikit-sparse], which PyPI has only as source code, so
install that from conda-forge first:

```bash
conda install -c conda-forge scikit-sparse
pip install neighbayes
```

Without conda, pip compiles scikit-sparse, which takes a C compiler and SuiteSparse 7.4 or
later (`brew install suite-sparse` on macOS, `libsuitesparse-dev` on Debian and Ubuntu).

`neighbayes` alone fits most of the spatial models, by Gibbs sampling. Four extras add to
it, and a fit that lacks one says which to install:

- `pip install "neighbayes[nuts]"` installs PyMC. `sampler="nuts"` needs it, and so do the
  models without a Gibbs sampler: the cross-sectional aspatial models (`OLS`, `SLX`, `Logit`,
  `Probit`, `NegBin`), `OLSFlow`, OLS and SLX panels without random effects, the dynamic panels, the
  Tobits, `SEMProbit` with spatial effects, Gaussian panels with random effects and
  `robust=True`, and `SARFlow` and `SEMFlow` with `robust=True` or `separable=True`.
- `pip install "neighbayes[polyagamma]"` installs polyagamma, for the Gibbs samplers of the
  aspatial count models (the `NegBin`, `ZINB` and `HurdleNegBin` panels, and `NegBinFlow`),
  and, without JAX, of the unrestricted `SARNegBinFlow`, `SARZINBFlow` and
  `SARHurdleNegBinFlow`.
- `pip install "neighbayes[jax]"` installs JAX and what the JAX Gibbs samplers use (equinox,
  sparsax, augax). They then run by default wherever a model has one. It also installs NumPyro
  and BlackJAX, which run PyMC's models by NUTS on JAX when `nuts` is installed too.
- `pip install "neighbayes[nuts,nutpie]"` adds nutpie, another NUTS backend for PyMC's models.

## Installing a development from source

For working with a development version, we recommend [miniforge]. To get started, clone this repository or download it manually then `cd` into the directory and run the following commands:

```bash
conda env create -f environment.yml
conda activate neighbayes
pip install -e ".[nuts,polyagamma,jax]"
```

The environment includes [pixi], which runs the project's commands and installs nothing:

```bash
pixi run test     # the default test suite
pixi task list    # the other commands
```

You can also [fork] the [knaaptime/neighbayes] repo and create a local clone of your fork. By making changes to your local clone and submitting a pull request to [knaaptime/neighbayes], you can contribute to the neighbayes development.

## Building the documentation

```bash
conda env create -f docs/docs_env.yml
conda activate neighbayes-docs
pip install --no-deps -e . git+https://github.com/ljwolf/geovalidate
cd docs && make html
```

Every notebook under `docs/source/` is executed during the build
(`nb_execution_mode = "force"`), and an error in any of them fails the build.
Expect a full build to take tens of minutes.

[3.12]: https://docs.python.org/3.12/
[scikit-sparse]: https://scikit-sparse.readthedocs.io/en/latest/
[miniforge]: https://github.com/conda-forge/miniforge
[fork]: https://help.github.com/articles/fork-a-repo/
[knaaptime/neighbayes]: https://github.com/knaaptime/neighbayes
[pixi]: https://pixi.prefix.dev/latest/
