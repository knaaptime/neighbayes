"""Conditional draws the JAX sweeps share."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular

from ._jax_slice import jax_slice_sample_1d


def gaussian_draw(P, h, key):
    """A draw of ``N(P⁻¹h, P⁻¹)``."""
    L = jnp.linalg.cholesky(P)
    noise = jax.random.normal(key, h.shape, dtype=jnp.float64)
    return cho_solve((L, True), h) + solve_triangular(L.T, noise, lower=False)


def dispersion_draw(loglik, alpha, sigma, nu, key, w=0.5):
    """``α`` under a half-*t*(``nu``, ``sigma``) prior, given ``loglik(log_alpha)``.

    A slice of width ``w`` on its log, which is held within ``±10``.
    """

    def log_density(log_a):
        a = jnp.exp(log_a)
        prior = -0.5 * (nu + 1.0) * jnp.log1p(a * a / (nu * sigma**2))
        return log_a + loglik(log_a) + prior

    log_a, _ = jax_slice_sample_1d(
        log_density, jnp.log(alpha), -10.0, 10.0, key=key, w=w
    )
    return jnp.exp(log_a)


def effects_sd_draw(sigma, ss, count, scale, key):
    """The sd of ``count`` effects with sum of squares ``ss``, under a half-*t*(3).

    A slice on its log.
    """

    def log_density(ls):
        s2 = jnp.exp(2.0 * ls)
        return -count * ls - 0.5 * ss / s2 - 2.0 * jnp.log1p(s2 / (3.0 * scale**2)) + ls

    ls, _ = jax_slice_sample_1d(
        log_density, jnp.log(sigma), -10.0, 10.0, key=key, w=0.5
    )
    return jnp.exp(ls)
