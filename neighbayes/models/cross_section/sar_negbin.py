r"""Spatial autoregressive negative binomial.

``SARNegBin`` propagates the negative binomial's own gamma disturbance through
the multiplier (:mod:`._spatial_negbin`).  Given time it is a panel, which takes
random unit effects inside the filter.
"""

from __future__ import annotations

import numpy as np

from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import CountDesigns
from ..base import SpatialModel
from ..priors import PanelCountPriors, SARNegBinPriors
from ._spatial_negbin import SpatialNegBinMixin


class SARNegBin(CountDesigns, SpatialNegBinMixin, CountPanelFEMixin, SpatialModel):
    r"""Bayesian SAR negative binomial.

    The multiplier propagates the negative binomial's own
    disturbance as well as the covariates:

    .. math::

        y_i \sim \mathrm{Poisson}(e^{\eta_i}), \qquad
        (I - \rho W)\eta = X\beta + \varepsilon, \qquad
        \varepsilon_i = \log\gamma_i,\;
        \gamma_i \sim \mathrm{Gamma}(\alpha, \alpha),

    so that :math:`\rho = 0` is :class:`NegBin`.  It is sampled by an exact
    Gibbs sweep over the log-means (:mod:`neighbayes.samplers.negbin`),
    on JAX by default; there is no NUTS path.  Its pointwise
    log-likelihood integrates each log-mean out given the rest, and its
    impacts are on the log-mean or, ``impacts(scale="count")``, the expected
    count.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``.  Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Non-negative integer counts of shape ``(n,)`` (matrix mode).
    X : array-like or pandas.DataFrame, optional
        Design matrix (matrix mode). A column of ones is added if it has no constant.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights, ``n × n`` (``N × N`` in a panel), row-standardized.
    priors : dict, optional
        Override default priors: ``beta_mu``, ``beta_sigma`` (default Gelman
        et al. 2008 on the log scale), ``rho_lower``, ``rho_upper``,
        ``alpha_sigma``, ``alpha_nu`` (Half-Student-t on α) and
        ``alpha_fixed`` (hold α; a large value is essentially Poisson).  See
        :class:`~neighbayes.models.priors.SARNegBinPriors`; a panel's are
        :class:`~neighbayes.models.priors.PanelCountPriors`, which add the
        effects' ``unit_effect_mu``, ``unit_effect_sd_scale``,
        ``time_effect_mu`` and ``time_effect_sigma``.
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
    time_col, unit_col : str, optional
        Formula-mode panel: the period and unit columns of ``data``.  Given
        time, the model is a panel, stacked by period, then unit.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods.
    unit_effects : {None, "random"}, default None
        A panel's random unit effects inside the filter, ``unit_effect``.  A
        cross-section takes none: one draw per observation is a disturbance,
        not a unit effect.
    time_effects : bool, default False
        A panel's fixed time effects, ``time_effect``, inside the filter with
        the covariates and each period's gamma disturbance.  With a
        row-standardized ``W`` the target then carries Lee and Yu's (2010)
        time-effects term, :math:`-T\log(1 - \rho)`, so that the period effects
        are flat on each period's log-mean level.
    mundlak : bool, default False
        Add the unit means of the time-varying columns to a panel's design
        (inside the filter), absorbing a correlation between the unit effects
        and ``X``.  Needs unit effects.
    """

    _has_panel = True
    _jacobian_param: str | None = "rho"

    _priors_cls = SARNegBinPriors
    _panel_priors_cls = PanelCountPriors
    _gibbs_key: tuple[str, str] | None = ("count", "cross_section")

    def _compute_impacts_posterior_static(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Impacts on the log-mean for each draw."""
        return self._sar_effects()
