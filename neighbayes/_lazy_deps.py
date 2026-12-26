"""Libraries that load on first use: PyMC and PyTensor, which are optional, and xarray.

PyMC builds and samples the NUTS models, and nothing else needs it.  The
``nuts`` extra installs it, with PyTensor.  ``from ..._lazy_deps import pm, pt``
(adjust the leading dots to the module's depth) therefore works without them,
and keeps ``from neighbayes.models import SAR`` fast with them (SPEC 1,
https://scientific-python.org/specs/spec-0001/): the import happens at the
first attribute access, ``pm.Model`` inside ``_build_pymc_model``, say.

ArviZ is not here: import it inside the functions that use it.  ``arviz_base``
asks ``lazy_loader`` for JAX and NumPyro when it is imported, and for a missing
package ``lazy_loader`` calls ``inspect.stack()``, which runs every lazily
loaded module waiting in ``sys.modules``.  A waiting ``arviz`` then imports in
the middle of ``arviz_base``'s own import and fails, so without the JAX extras
the first NUTS fit, or ``import arviz_plots``, raised ``ImportError``
(``tests/test_imports.py``).  ``xarray`` does not import ``arviz_base`` when
loaded, so it stays here.
"""

from __future__ import annotations

import importlib

import lazy_loader as _lazy


class _PyMCModule:
    """A module of PyMC or PyTensor, imported when an attribute is first read."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        if attr.startswith("__"):  # pickle and inspect ask; do not import for them
            raise AttributeError(attr)
        try:
            module = importlib.import_module(self._name)
        except ModuleNotFoundError as err:
            if (err.name or "").partition(".")[0] not in ("pymc", "pytensor"):
                raise
            raise ModuleNotFoundError(
                "sampler='nuts', and any model without a Gibbs sampler, requires "
                "PyMC, which is not installed. "
                "Install with: pip install 'neighbayes[nuts]'",
                name=err.name,
            ) from err
        return getattr(module, attr)


pm = _PyMCModule("pymc")
pt = _PyMCModule("pytensor.tensor")
pts = _PyMCModule("pytensor.sparse")
# Posterior containers are ``xarray.DataTree`` (ArviZ >= 1).
xr = _lazy.load("xarray")
