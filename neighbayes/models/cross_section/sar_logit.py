r"""SAR logit: the latent SAR.

.. math::

    y_i = \mathbf 1\{y^*_i > 0\}, \qquad
    y^* = (I - \rho W)^{-1}(X\beta + \varepsilon), \qquad
    \varepsilon_i \sim \mathrm{Logistic}(0, 1)

The multiplier propagates the logit's own disturbance, so :math:`\rho = 0` is
the logit (:mod:`._latent_binary`).
"""

from __future__ import annotations

import numpy as np

from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import BinaryDesigns
from ..base import SpatialModel
from ..priors import SARLogitPriors
from ._latent_binary import LatentLogitMixin


class SARLogit(
    BinaryDesigns,
    LatentLogitMixin,
    CountPanelFEMixin,
    SpatialModel,
):
    """Bayesian SAR logit, the latent SAR.

    .. math::

        y_i = \\mathbb 1\\{y^*_i > 0\\}, \\qquad
        (I - \\rho W) y^* = X\\beta + \\varepsilon, \\qquad
        \\varepsilon_i \\sim \\mathrm{Logistic}(0, 1),

    whose ρ = 0 member is the logit.  It is sampled by an exact Gibbs sweep over
    the latent utilities and the Kolmogorov scales of the logistic (Albert & Chib
    1993; Holmes & Held 2006): on JAX by default (the ``backend`` extra), the
    utilities by color class, or with ``backend="numpy"`` one at a time.  There is
    no NUTS path, the likelihood being an orthant probability.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``. Requires
        ``data``. An intercept is included by default; suppress with
        ``"y ~ x - 1"``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Binary dependent variable of shape ``(n,)``. Required in matrix
        mode. Must contain only 0 and 1.
    X : array-like or pandas.DataFrame, optional
        Design matrix. Required in matrix mode.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights of shape ``(n, n)``.
    priors : dict or SARLogitPriors, optional
        Override default priors. Supported keys:

        - ``rho_lower`` (float, default -0.999): Lower bound of the
          Uniform prior on :math:`\\rho`.
        - ``rho_upper`` (float, default 0.999): Upper bound of the
          Uniform prior on :math:`\\rho`.
        - ``beta_mu``, ``beta_sigma`` (float or array, default Gelman et al.
          2008, :func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): Normal prior on :math:`\\beta`, on the logit scale (inputs centered, the centered intercept at scale 10, a numeric slope at ``2.5 / (2 sd(x_j))``).

    logdet_method : {"eigenvalue", "cheb", "aaa", "spline", "stochastic"}, optional
        How ``log|I - rho*W|`` is computed over rho: summed over the
        eigenvalues of ``W``; interpolated (Chebyshev, AAA rational, or cubic
        spline) through values from a sparse factorization, exact to the
        interpolant's tolerance; or expanded stochastically with no
        factorization, the one method with sampling error.  ``None`` (default)
        selects from the size and symmetry of ``W``: ``"eigenvalue"`` for
        ``n <= 500``; ``"aaa"`` up to ``n = 60000``
        (``NEIGHBAYES_LOGDET_FACTOR_MAX_N``) unless the factorization's fill-in
        would dominate; ``"stochastic"`` beyond.
    logdet_decomp : {"auto", "chol", "lu"}, default "auto"
        The factorization an interpolating method uses: sparse Cholesky
        (undirected ``W``; scikit-sparse CHOLMOD) or sparse LU (KLU or UMFPACK,
        chosen by the sparsity pattern).  ``"auto"`` takes ``"chol"`` where the
        method has it and ``W`` is undirected, else ``"lu"``.  Ignored by
        ``"eigenvalue"`` and ``"stochastic"``; ``"spline"`` on ``"chol"``
        raises.
    robust : bool, default False
        Not supported. Raises ``NotImplementedError`` if True.
    unit_effects : {None, "random", "spatial"}, optional
        A panel's unit effects inside the filter, :math:`(I - \\rho W)y^*_t
        = X_t\\beta + c + \\varepsilon_t`: independent, or with a SAR of their
        own, :math:`c - \\mu = \\lambda W(c - \\mu) + u`
        (``unit_effect_lam``).  Panels are sampled on the NumPy backend.
    time_effects : bool, default False
        A panel's period effects, ``time_effect``.
    mundlak : {False, True, "durbin"}, default False
        A panel's Mundlak terms: the unit means of the time-varying columns
        (``{x}_mean``), and with ``"durbin"`` their spatial lag
        (``W_{x}_mean``).  Needs unit effects.  Impacts leave them out.

    Notes
    -----
    Impacts are on the latent index (``scale="logodds"``) or on
    :math:`P(y_i = 1)` (``scale="probability"``).  ``fit()`` does not accept
    ``target_accept``, a NUTS argument.
    """

    _spatial_params: tuple[str, ...] = ("rho",)
    _lag_terms: tuple[str, ...] = ("Wy",)
    _jacobian_param: str | None = "rho"
    _gibbs_class: str | None = None  # Gibbs-only, no NUTS
    _model_type: str = "sar_logit"
    _gibbs_key: tuple[str, str] | None = ("binary_latent", "cross_section")
    _priors_cls = SARLogitPriors
    _DESIGNS = {"latent": {}}
    _latent_process = "sar"
    _binary_panel = True

    def _compute_impacts_posterior(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Impacts on the latent index for each draw."""
        return self._sar_effects()
