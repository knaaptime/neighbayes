"""Lazy loading (SPEC 1): imports stay cheap, and what they defer is there.

``spec1.yml`` runs this file against an installed wheel, which also shows that
the stubs ship: ``lazy_loader`` reads them when a package is imported.

Importing neighbayes must also leave ArviZ usable, which on a machine without
the JAX extras holds only with care.

``arviz_base`` asks ``lazy_loader`` for JAX and NumPyro when it is imported.
For a missing package ``lazy_loader`` calls ``inspect.stack()``, which reads
``__file__`` from every entry in ``sys.modules`` and so runs any lazily loaded
module still waiting there.  A lazily loaded ``arviz`` left in ``sys.modules``
by neighbayes would then import itself in the middle of ``arviz_base``'s import
and fail on the half-initialized module.  PyMC imports ``arviz_base`` after
every NUTS fit, and users import ``arviz_plots`` to plot.
"""

import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import neighbayes

_ROOT = Path(neighbayes.__file__).parent
_STUBS = sorted(_ROOT.rglob("__init__.pyi"))

# The modules docs/source/api.rst documents.
_DOCUMENTED = [
    "neighbayes.config",
    "neighbayes.dgp",
    "neighbayes.diagnostics",
    "neighbayes.diagnostics.lmtests",
    "neighbayes.graph",
    "neighbayes.logdet",
    "neighbayes.models",
    "neighbayes.models.priors",
]

_IMPORT_PACKAGE = """
import sys

before = set(sys.modules)
import neighbayes

loaded = {name.partition(".")[0] for name in set(sys.modules) - before}
print(*sorted(loaded - sys.stdlib_module_names - {"neighbayes", "lazy_loader"}))
"""

_IMPORT_MODEL = """
import sys

from neighbayes.models import SAR

print(*[name for name in ("pymc.sampling", "arviz", "jax") if name in sys.modules])
"""

_IMPORT_ARVIZ = """
import sys

for name in ("jax", "numpyro"):
    sys.modules[name] = None  # the import fails and find_spec returns None
from neighbayes.models import SAR
import {module}
"""


def _run(script, **env):
    """Run ``script`` in a fresh interpreter and return what it prints."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "EAGER_IMPORT": "", **env},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout.strip()


def test_importing_the_package_loads_no_dependency():
    assert _run(_IMPORT_PACKAGE) == ""


def test_importing_a_model_class_defers_the_fitting_libraries():
    """PyMC, ArviZ and JAX are needed when a model is fit, not before."""
    assert _run(_IMPORT_MODEL) == ""


def test_the_package_imports_with_lazy_loading_disabled():
    """SPEC 1's own check: ``EAGER_IMPORT`` loads every name at once."""
    _run("import neighbayes", EAGER_IMPORT="1")


@pytest.mark.parametrize("module", _DOCUMENTED)
def test_a_documented_module_is_reachable_from_its_parent(module):
    """``neighbayes.config`` works only if the stub of ``neighbayes`` names it."""
    parent, _, name = module.rpartition(".")
    assert name in importlib.import_module(parent).__all__


def test_type_information_ships():
    assert (_ROOT / "py.typed").is_file()


@pytest.mark.parametrize("module", ["arviz_base", "arviz_plots"])
def test_arviz_imports_after_a_model_class_without_jax(module):
    _run(_IMPORT_ARVIZ.format(module=module))


@pytest.mark.parametrize(
    "stub", _STUBS, ids=lambda p: ".".join(p.parent.relative_to(_ROOT.parent).parts)
)
def test_every_name_in_a_stub_resolves(stub):
    """Lazy loading hides a wrong name until something asks for it."""
    package = importlib.import_module(
        ".".join(stub.parent.relative_to(_ROOT.parent).parts)
    )
    names = [
        alias.asname or alias.name
        for node in ast.walk(ast.parse(stub.read_text()))
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    assert names
    assert [name for name in names if not hasattr(package, name)] == []
