# Installation

Currently, neighbayes supports Python >= [3.12]. Please make sure that you are operating in a Python 3 environment.

## Installing a released version

`neighbayes` is on PyPI:

```bash
pip install neighbayes
```

## Installing a development from source

For working with a development version, we recommend [miniforge]. To get started, clone this repository or download it manually then `cd` into the directory and run the following commands:

```bash
conda env create -f environment.yml
conda activate neighbayes
pip install -e .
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
conda activate neighbayes
cd docs && make html
```

Every notebook under `docs/source/` is executed during the build
(`nb_execution_mode = "force"`), and an error in any of them fails the build.
Expect a full build to take tens of minutes.

[3.12]: https://docs.python.org/3.12/
[miniforge]: https://github.com/conda-forge/miniforge
[fork]: https://help.github.com/articles/fork-a-repo/
[knaaptime/neighbayes]: https://github.com/knaaptime/neighbayes
[python package index]: https://pypi.org/project/neighbayes/
[pixi]: https://pixi.prefix.dev/latest/
