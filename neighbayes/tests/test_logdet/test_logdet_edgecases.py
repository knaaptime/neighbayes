"""Fast edge-case tests for logdet utilities."""

from __future__ import annotations

import pytest

from neighbayes import _logdet as logdet


def test_resolve_logdet_bounds_uses_prior_by_default():
    out = logdet.resolve_logdet_bounds(
        "eigenvalue",
        n=5,
        priors={"rho_lower": -0.7, "rho_upper": 0.8},
    )
    assert out.method == "eigenvalue"
    assert out.source == "prior"
    assert out.rho_min <= -0.6
    assert out.rho_max >= 0.7


def test_resolve_logdet_bounds_rejects_bad_override_pair():
    with pytest.raises(ValueError, match="provided together"):
        logdet.resolve_logdet_bounds(
            "eigenvalue",
            n=5,
            rho_min=-0.5,
            rho_max=None,
        )
