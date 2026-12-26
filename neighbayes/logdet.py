r"""The log-determinant :math:`\log|I - \rho W|` as a function of ρ.

:func:`fit_logdet` does the linear algebra once and returns an object that
evaluates the log-determinant, its derivative, and their PyTensor and JAX forms
for a few microseconds a call.  The models use the same objects; this module is
for likelihoods written outside them.

>>> from neighbayes.logdet import fit_logdet
>>> logdet = fit_logdet(W)               # W: a libpysal Graph or a matrix
>>> logdet.value(0.4)                    # a float
>>> logdet.values(draws)                 # one value per draw of ρ
>>> logdet.gradient(draws)               # d/dρ log|I − ρW| = −tr(W (I − ρW)⁻¹)
>>> pm.Potential("jacobian", logdet.symbolic(rho))
"""

from ._logdet import (
    ChebyshevLogdet,
    EigenvalueLogdet,
    Logdet,
    RationalLogdet,
    SplineLogdet,
    fit_key,
    jax_evaluator,
    logdet_key,
)
from .graph import _weights_to_csr

__all__ = [
    "fit_logdet",
    "Logdet",
    "EigenvalueLogdet",
    "ChebyshevLogdet",
    "RationalLogdet",
    "SplineLogdet",
    "jax_evaluator",
]


def fit_logdet(
    W,
    method: str | None = None,
    decomp: str = "auto",
    *,
    rho_min: float = -1.0,
    rho_max: float = 1.0,
    T: int = 1,
) -> Logdet:
    """Fit ``T · log|I − ρW|`` on ``[rho_min, rho_max]``.

    Parameters
    ----------
    W : libpysal.graph.Graph, scipy.sparse matrix or array
        Spatial weights, scaled so that ``I − ρW`` is nonsingular on the
        interval; row-standardized weights are for ``|ρ| < 1``.
    method : {"eigenvalue", "cheb", "aaa", "spline", "stochastic"}, optional
        The approximation over ρ, as the models' ``logdet_method``.  ``None``
        picks one from the size and symmetry of ``W``.
    decomp : {"auto", "chol", "lu"}, default "auto"
        What supplies the exact values the interpolating methods fit, as the
        models' ``logdet_decomp``.  ``"chol"`` needs an undirected ``W``.
    rho_min, rho_max : float, default -1 and 1
        The interval to fit.  Every method but ``"eigenvalue"`` approximates on
        it, and the approximation is not valid outside.  Some methods stop at
        ±0.99; the result's ``rho_min`` and ``rho_max`` say what was fitted.
    T : int, default 1
        How many times the log-determinant is counted: the periods of a panel.

    Returns
    -------
    Logdet
        An :class:`EigenvalueLogdet`, :class:`ChebyshevLogdet`,
        :class:`RationalLogdet` or :class:`SplineLogdet`, by method.  The last 64
        fits are kept, so asking again for the same one costs nothing.
    """
    W = _weights_to_csr(W)
    return fit_key(W, logdet_key(method, decomp, W=W), rho_min, rho_max, T)
