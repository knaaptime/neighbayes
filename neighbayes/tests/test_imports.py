"""Every lazily loaded name resolves, and importing neighbayes leaves ArviZ usable.

The second holds on a machine without the JAX extras only with care.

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
import subprocess
import sys
from pathlib import Path

import pytest

import neighbayes

_ROOT = Path(neighbayes.__file__).parent
_STUBS = sorted(_ROOT.rglob("__init__.pyi"))

_SCRIPT = """
import sys

for name in ("jax", "numpyro"):
    sys.modules[name] = None  # the import fails and find_spec returns None
from neighbayes.models import SAR
import {module}
"""


@pytest.mark.parametrize("module", ["arviz_base", "arviz_plots"])
def test_arviz_imports_after_a_model_class_without_jax(module):
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(module=module)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]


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
