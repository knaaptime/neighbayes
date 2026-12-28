"""Spatial Lag X (SLX) Model.

y = X @ beta1 + W @ X @ beta2 + epsilon,  epsilon ~ N(0, sigma^2 I)

No spatial lag on y, so no Jacobian adjustment is needed and NUTS
converges without difficulty.
"""

from __future__ import annotations

import numpy as np

from .._mixins import GaussianLikelihoodMixin, GaussianPredictionMixin
from .._mixins._designs import GaussianDesigns
from ..base import SpatialModel
from ..panel._dynamic import _SLXDynamic
from ..panel._re import RandomEffectsMixin
from ..priors import PanelSLXDynamicPriors, PanelSLXREPriors, SLXPriors


class SLX(
    GaussianDesigns,
    RandomEffectsMixin,
    _SLXDynamic,
    GaussianPredictionMixin,
    GaussianLikelihoodMixin,
    SpatialModel,
):
    """Bayesian SLX (Spatial Lag X) model.

    Adds spatial lags of the regressors :math:`X` to a standard linear
    model, without any spatial dependence in :math:`y`:

    .. math::
        y = X\\beta + WX\\theta + \\varepsilon,
        \\quad \\varepsilon \\sim N(0, \\sigma^2 I).

    The sampled coefficient vector stacks the local and lagged-regressor
    blocks as :math:`[\\beta, \\theta]`. There is no Jacobian term
    because there is no spatial lag of :math:`y`.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``. Requires
        ``data``. Intercept is included by default; suppress with
        ``"y ~ x - 1"``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Dependent variable of shape ``(n,)``. Required in matrix mode.
    X : array-like or pandas.DataFrame, optional
        Design matrix. Required in matrix mode. DataFrame columns are
        preserved as feature names. A column of ones is added if it has no constant.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights of shape ``(n, n)``. Used to construct the
        ``WX`` block. Accepts a :class:`libpysal.graph.Graph` or any
        :class:`scipy.sparse` matrix; legacy ``libpysal.weights.W`` is
        not accepted (use ``w.sparse`` or
        ``libpysal.graph.Graph.from_W(w)``). Should be row-standardized.
    priors : dict, optional
        Override default priors. Supported keys:

        - ``beta_mu`` (array or float, optional): Normal prior mean for
          coefficients :math:`[\beta, \theta]`.
        - ``beta_sigma`` (array or float, optional): Normal prior std for
          coefficients. Both default to the Normal form of Gelman et al.'s
          (2008) prior (:func:`~neighbayes.models._base._shared.gelman_default_beta_cov`).
        - ``sigma2_alpha`` (float, default 2.0): Shape of the
          InverseGamma prior on :math:`\\sigma^2`.
        - ``sigma2_beta`` (float, default ``Var(y)``, or the variance of
          ``y`` within units beside random unit effects): Scale of the
          InverseGamma prior on :math:`\\sigma^2`.
        - ``nu`` (float, default 4.0): Fixed Student-t degrees of
          freedom (only used when ``robust=True``).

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
        If True, replace the Normal error with Student-t. See *Robust
        regression* below.
    durbin_vars : list of str, optional
        Names of X columns to spatially lag. By default all
        non-constant columns are lagged. Pass a subset to restrict
        which variables receive a spatial lag, e.g.
        ``durbin_vars=["income", "density"]``. SLX requires at least one
        WX column; if filtering eliminates all of them a ValueError is
        raised.

    time_col, unit_col : str, optional
        Formula-mode panel: the period and unit columns of ``data``.  Given
        time, the model is a panel, stacked by period, then unit.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods; ``T=1`` is the
        cross-section.
    unit_effects : {None, "fixed", "random", "spatial", "double"}, default None
        Panel unit effects.  ``"fixed"`` applies the within transformation (with
        Lee and Yu's 2010 likelihood dimensions).  ``"random"`` draws a normal
        effect per unit, ``unit_effect`` with sd ``unit_effect_sd`` (priors
        ``unit_effect_sd_nu`` and ``unit_effect_sd_scale``, half-Cauchy on
        ``sd(y)`` by default).  ``"spatial"`` gives the effects a SAR of their
        own, with parameter ``unit_effect_lam``.  ``"double"`` is ``"spatial"``
        with ``mundlak="durbin"``: effects correlated with the covariates and
        with their neighbors'.
    mundlak : {False, True, "durbin"}, default False
        Beside ``"random"`` or ``"spatial"`` effects, adds the unit means of the
        time-varying covariates (``{x}_mean``), and with ``"durbin"`` the means'
        spatial lags (``W_{x}_mean``).  The unit means of the lagged
        covariates are those lags, so ``True`` includes them.  Impacts leave them out.
    time_effects : bool, default False
        Time effects (panels): removed by the within transformation, or with
        random unit effects estimated as shifts from the first period,
        ``time_effect`` (priors ``time_effect_mu`` and ``time_effect_sigma``).
    dynamic : bool, default False
        Add the time lag :math:`\\phi y_{t-1}` (priors ``phi_lower``,
        ``phi_upper``).  A dynamic panel takes no unit effects (Nickell
        1981).
    centered : bool, default False
        With ``unit_effects="random"``, sample the effects centered under NUTS
        rather than as :math:`\\alpha_i = \\sigma_\\alpha z_i`; better when every
        unit has many observations.

    Notes
    -----
    Direct effects equal :math:`\\beta` and indirect effects equal
    :math:`\\theta`. There is no global spillover multiplier because
    :math:`y` has no spatial autoregression.

    **Robust regression**

    When ``robust=True``, the error distribution is changed from Normal
    to Student-t:

    .. math::

        \\varepsilon \\sim t_\\nu(0, \\sigma^2 I)

    where :math:`\\nu` is a **fixed** hyperparameter set by ``priors={"nu": value}``
    (default 4, LeSage's ``rval``); larger values approach the Normal.  Values
    must exceed 2 so the variance exists.
    """

    _DESIGNS = {
        "static": {},
        "random": {
            "_priors_cls": PanelSLXREPriors,
            "_gibbs_key": ("gaussian", "panel_re"),
        },
        "dynamic": {
            "_priors_cls": PanelSLXDynamicPriors,
            "_likelihood": "",
            "_lee_yu": False,
        },
    }

    _priors_cls = SLXPriors
    _jacobian_param: str | None = None
    _has_wx_in_beta: bool = True
    _model_type: str = "slx"
    _likelihood: str = "gaussian"  # NUTS-only but for random effects

    def _compute_impacts_posterior_static(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute direct, indirect, and total effects for each posterior draw.

        For the SLX model (no :math:`\\rho`) the impact for a lagged covariate
        is :math:`\\text{Direct}_k = \\beta_{1k} + \\beta_{2k}\\,
        \\overline{\\text{diag}}(W)` and :math:`\\text{Total}_k = \\beta_{1k}
        + \\beta_{2k}\\,\\overline{\\text{rowsum}}(W)`; effects are reported for
        the spatially lagged covariates only.

        Returns
        -------
        tuple of np.ndarray
            ``(direct_samples, indirect_samples, total_samples)``, each of
            shape ``(G, k_wx)``.
        """
        return self._slx_effects()
