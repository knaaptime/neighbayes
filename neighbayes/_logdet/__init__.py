"""Log-determinant computation for spatial econometric models.

A model names its log-determinant by ``logdet_method`` (the approximation over
ρ: ``eigenvalue``, ``cheb``, ``aaa``, ``spline`` or ``stochastic``) and
``logdet_decomp`` (what supplies the exact values: ``chol`` or ``lu``).  :mod:`._config` documents the
names, the auto-selection and the internal keys.  :func:`fit_key` turns a key
and ``W`` into a :class:`Logdet`, which evaluates it for every backend.
:mod:`neighbayes.logdet` is the public face of both.
"""

from ._aaa import (
    AAAContext,
    CholAAAContext,
    aaa_logdet_precompute,
    chol_aaa_logdet_precompute,
)
from ._cheb_stochastic import (
    ChebStochasticPrecompute,
    cheb_stochastic_logdet_eval,
    cheb_stochastic_logdet_precompute,
)
from ._chol_cheb import chol_cheb_logdet_precompute
from ._config import (
    LOGDET_DECOMPS,
    LOGDET_METHODS,
    VALID_LOGDET_METHODS,
    LogdetBounds,
    LogDetMethod,
    logdet_key,
    logdet_label,
    resolve_logdet_bounds,
    resolve_logdet_method,
)
from ._fit import fit_key
from ._representations import (
    ChebyshevLogdet,
    EigenvalueLogdet,
    Logdet,
    RationalLogdet,
    SplineLogdet,
    jax_evaluator,
)

__all__ = [
    # Config
    "LogDetMethod",
    "LogdetBounds",
    "VALID_LOGDET_METHODS",
    "LOGDET_METHODS",
    "LOGDET_DECOMPS",
    "logdet_key",
    "logdet_label",
    "resolve_logdet_method",
    "resolve_logdet_bounds",
    # The fitted log-determinant
    "fit_key",
    "Logdet",
    "EigenvalueLogdet",
    "ChebyshevLogdet",
    "RationalLogdet",
    "SplineLogdet",
    "jax_evaluator",
    # Stochastic Chebyshev
    "ChebStochasticPrecompute",
    "cheb_stochastic_logdet_precompute",
    "cheb_stochastic_logdet_eval",
]
