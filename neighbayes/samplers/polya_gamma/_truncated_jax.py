"""JAX twins of the zero-truncated NB2 pieces in :mod:`._truncated`.

Each takes every cell with ``pos``, the mask of the positive ones; the others
contribute nothing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

from .._utils._jax_utils import make_pg_draw
from ._truncated import _M_MAX


def _log_p0(eta, alpha):
    """``log NB(0; e^η, α)``, kept below 0."""
    la = jnp.log(alpha)
    return jnp.minimum(alpha * (la - jnp.logaddexp(eta, la)), -1e-300)


def working_data(y, eta, pos, alpha, key):
    """The Pólya–Gamma weights and working response, ``(ω, z)``, 0 off ``pos``."""
    k_m, k_pg = jax.random.split(key)
    la = jnp.log(alpha)
    u = jax.random.uniform(k_m, eta.shape, minval=1e-300, maxval=1.0)
    m = jnp.minimum(jnp.floor(jnp.log(u) / _log_p0(eta, alpha)), _M_MAX)
    h = jnp.where(pos, y + alpha * (1.0 + m), 1.0)
    omega = make_pg_draw()(h, jnp.clip(eta - la, -20.0, 20.0), k_pg)
    omega = jnp.where(pos, omega, 0.0)
    safe = jnp.where(pos, omega, 1.0)
    return omega, jnp.where(pos, 0.5 * (y - alpha * (1.0 + m)) / safe + la, 0.0)


def loglik(y, eta, pos, alpha):
    """``Σ log tNB(y; e^η, α)`` up to terms in ``y`` alone."""
    log_mu_a = jnp.logaddexp(eta, jnp.log(alpha))
    log_p0 = _log_p0(eta, alpha)
    log_1m_p0 = jnp.where(
        log_p0 > -0.6931471805599453,
        jnp.log(-jnp.expm1(log_p0)),
        jnp.log1p(-jnp.exp(log_p0)),
    )
    ll = gammaln(y + alpha) - gammaln(alpha) + y * (eta - log_mu_a) + log_p0 - log_1m_p0
    return jnp.sum(jnp.where(pos, ll, 0.0))
