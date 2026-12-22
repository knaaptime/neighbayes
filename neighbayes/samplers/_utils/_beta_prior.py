"""The coefficient prior as the samplers consume it: mean, precision, log density.

The default prior is Gelman et al.'s (2008) in its Normal form
(:func:`neighbayes.models._base._shared.gelman_default_beta_cov`): independent on
the centered inputs, so on the design's own coefficients it has a full covariance,
the intercept correlated with each slope through its input's mean.  A user who
sets ``beta_sigma`` gets the diagonal prior they asked for.  Every sampler reads
the prior through these helpers, so the NUTS and Gibbs paths of a model target
one posterior whichever form it takes.
"""

from __future__ import annotations

import numpy as np


def beta_prior_moments(
    beta_mu, beta_sigma, beta_cov, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(mu, cov)`` as length-``k`` and ``k x k`` arrays: ``beta_cov`` when given,
    else ``diag(beta_sigma**2)``, scalars broadcast."""
    mu = np.broadcast_to(np.asarray(beta_mu, dtype=np.float64), (k,)).copy()
    if beta_cov is not None:
        cov = np.asarray(beta_cov, dtype=np.float64)
        if cov.shape != (k, k):
            raise ValueError(f"beta_cov has shape {cov.shape}, expected {(k, k)}")
        return mu, 0.5 * (cov + cov.T)
    sd = np.broadcast_to(np.asarray(beta_sigma, dtype=np.float64), (k,))
    return mu, np.diag(sd**2)


def beta_prior_precision(
    beta_mu, beta_sigma, beta_cov, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mu, P0, P0 @ mu)``: the prior mean, its precision matrix, and the
    precision-weighted mean that enters a conjugate β block's right-hand side."""
    mu, cov = beta_prior_moments(beta_mu, beta_sigma, beta_cov, k)
    if beta_cov is None:
        P0 = np.diag(1.0 / np.diag(cov))
    else:
        L = np.linalg.cholesky(cov)
        Linv = np.linalg.solve(L, np.eye(k))
        P0 = Linv.T @ Linv
        P0 = 0.5 * (P0 + P0.T)
    return mu, P0, P0 @ mu


def priors_precision(priors, k: int, prefix: str = "beta"):
    """:func:`beta_prior_precision` from a priors object's ``{prefix}_mu``,
    ``{prefix}_sigma`` and optional ``{prefix}_cov`` fields."""
    return beta_prior_precision(
        getattr(priors, f"{prefix}_mu"),
        getattr(priors, f"{prefix}_sigma"),
        getattr(priors, f"{prefix}_cov", None),
        k,
    )


def beta_prior_logpdf(beta: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Log density of ``N(mu, cov)`` at each row of ``beta`` (shape ``(..., k)``)."""
    beta = np.asarray(beta, dtype=np.float64)
    k = mu.shape[0]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (beta - mu).reshape(-1, k).T).T
    out = (
        -0.5 * np.sum(z**2, axis=-1)
        - np.sum(np.log(np.diag(L)))
        - 0.5 * k * np.log(2.0 * np.pi)
    )
    return out.reshape(beta.shape[:-1])


def append_independent(cov, sd) -> np.ndarray | None:
    """``cov`` extended block-diagonally by independent Normal priors with
    standard deviations ``sd`` (the period effects appended to ``β``, say);
    ``None`` stays ``None``, the diagonal prior the ``sigma`` fields carry."""
    if cov is None:
        return None
    cov = np.asarray(cov, dtype=np.float64)
    sd = np.atleast_1d(np.asarray(sd, dtype=np.float64))
    k, m = cov.shape[0], sd.size
    out = np.zeros((k + m, k + m))
    out[:k, :k] = cov
    out[k:, k:] = np.diag(sd**2)
    return out
