"""Unit tests for ``prepare_compile_kwargs`` and the JAX probe."""

from __future__ import annotations

import warnings

import pytest

from neighbayes._backends import sampler_helpers as _sampler
from neighbayes._backends.sampler_helpers import prepare_compile_kwargs


@pytest.fixture(autouse=True)
def _clear_caches():
    """Reset module-level caches between tests."""
    _sampler._has_module.cache_clear()
    _sampler._warn_once.cache_clear()
    yield
    _sampler._has_module.cache_clear()
    _sampler._warn_once.cache_clear()


def test_non_pymc_sampler_passthrough():
    # JAX-backed samplers ("blackjax", "numpyro") get a default
    # chain_method="vectorized" so multiple chains run in one
    # XLA-compiled batched call. They still must not receive
    # compile_kwargs (only the "pymc" sampler uses it).
    out = prepare_compile_kwargs({"random_seed": 0}, "blackjax")
    assert out == {
        "random_seed": 0,
        "nuts_sampler_kwargs": {"chain_method": "vectorized"},
    }
    assert "compile_kwargs" not in out


def test_jax_sampler_chain_method_user_override():
    user = {"nuts_sampler_kwargs": {"chain_method": "parallel"}}
    out = prepare_compile_kwargs(user, "numpyro")
    assert out["nuts_sampler_kwargs"] == {"chain_method": "parallel"}


def test_nutpie_sampler_untouched():
    out = prepare_compile_kwargs({"random_seed": 0}, "nutpie")
    assert out == {"random_seed": 0}


def test_pymc_with_numba_injects_numba_mode(monkeypatch):
    monkeypatch.setattr(
        _sampler, "_has_module", lambda name: True if name == "numba" else False
    )
    out = prepare_compile_kwargs({}, "pymc")
    assert out == {"compile_kwargs": {"mode": "NUMBA"}}


def test_pymc_user_override_wins(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: True)
    user = {"compile_kwargs": {"mode": "FAST_RUN"}}
    out = prepare_compile_kwargs(user, "pymc")
    assert out == {"compile_kwargs": {"mode": "FAST_RUN"}}


def test_pymc_user_empty_compile_kwargs_respected(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: True)
    out = prepare_compile_kwargs({"compile_kwargs": {}}, "pymc")
    assert out == {"compile_kwargs": {}}


def test_pymc_without_numba_warns_and_passthrough(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = prepare_compile_kwargs({"random_seed": 1}, "pymc")
    assert out == {"random_seed": 1}
    assert any("numba is not installed" in str(w.message) for w in caught)


def test_pymc_warning_emitted_once(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepare_compile_kwargs({}, "pymc")
        prepare_compile_kwargs({}, "pymc")
    matches = [w for w in caught if "numba is not installed" in str(w.message)]
    assert len(matches) == 1


def test_does_not_mutate_input(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: True)
    original = {"random_seed": 7}
    out = prepare_compile_kwargs(original, "pymc")
    assert original == {"random_seed": 7}
    assert out is not original


def test_none_sample_kwargs(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: True)
    out = prepare_compile_kwargs(None, "pymc")
    assert out == {"compile_kwargs": {"mode": "NUMBA"}}


def test_jax_without_equinox_is_not_available(monkeypatch):
    # Other packages bring jax without equinox; the JAX Gibbs kernels import
    # equinox, so the probe must not report JAX as usable.
    monkeypatch.setattr(_sampler, "_has_module", lambda name: name != "equinox")
    assert _sampler.missing_jax_modules() == ("equinox",)
    assert not _sampler.jax_available()


def test_jax_available_with_every_kernel_module(monkeypatch):
    monkeypatch.setattr(_sampler, "_has_module", lambda name: True)
    assert _sampler.missing_jax_modules() == ()
    assert _sampler.jax_available()


def test_auto_takes_numpy_when_jax_lacks_equinox(monkeypatch):
    from neighbayes.samplers._registry import resolve_backend_for

    monkeypatch.setattr(_sampler, "_has_module", lambda name: name != "equinox")
    jax_ok = _sampler.jax_available()
    assert resolve_backend_for("auto", {"jax", "numpy"}, jax_ok=jax_ok) == "numpy"


def test_explicit_jax_names_the_missing_modules(monkeypatch):
    from neighbayes.samplers._registry import resolve_backend_for

    monkeypatch.setattr(
        _sampler, "_has_module", lambda name: name not in ("equinox", "augax")
    )
    jax_ok = _sampler.jax_available()
    with pytest.raises(ImportError, match=r"missing: equinox, augax"):
        resolve_backend_for("jax", {"jax", "numpy"}, jax_ok=jax_ok)


@pytest.mark.parametrize("jax_loaded", [False, True])
@pytest.mark.parametrize("processor, start", [("arm", "spawn"), ("i386", None)])
def test_macos_starts_workers_as_pymc_does(monkeypatch, processor, start, jax_loaded):
    """Forked workers crash in Accelerate; Intel Macs are PyMC's to decide."""
    import platform
    import sys

    prepare = _sampler.prepare_mp_context
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "processor", lambda: processor)
    if jax_loaded:
        monkeypatch.setitem(sys.modules, "jax", object())
    else:
        monkeypatch.delitem(sys.modules, "jax", raising=False)
    assert prepare({}, "pymc").get("mp_ctx") == start
    assert prepare({"mp_ctx": "fork"}, "pymc") == {"mp_ctx": "fork"}
    assert prepare({}, "nutpie") == {}


def test_no_fork_once_jax_is_loaded(monkeypatch):
    """Forking a process that holds JAX's threads can deadlock the workers."""
    import multiprocessing
    import platform
    import sys

    prepare = _sampler.prepare_mp_context
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        multiprocessing, "get_all_start_methods", lambda: ["fork", "forkserver"]
    )
    monkeypatch.setitem(sys.modules, "jax", object())
    assert prepare({}, "pymc") == {"mp_ctx": "forkserver"}
    assert prepare(None, "pymc") == {"mp_ctx": "forkserver"}
    assert prepare({"mp_ctx": "fork"}, "pymc") == {"mp_ctx": "fork"}
    assert prepare({}, "numpyro") == {}
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    assert prepare({}, "pymc") == {}  # Windows, which never forks
    monkeypatch.delitem(sys.modules, "jax")
    monkeypatch.setattr(
        multiprocessing, "get_all_start_methods", lambda: ["fork", "forkserver"]
    )
    assert prepare({}, "pymc") == {}
