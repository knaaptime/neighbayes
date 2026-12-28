"""Spatial Durbin Error Model (SDEM).

y = X @ beta1 + W @ X @ beta2 + u,
u = lambda * W @ u + epsilon,  epsilon ~ N(0, sigma^2 I)

Combines spatially lagged covariates (SLX) with a spatially autocorrelated
error process (SEM). No spatial lag on y, so rho is absent.
Jacobian log|I - lambda*W| is required for the error process.
"""

from __future__ import annotations

import numpy as np

from .._mixins import GaussianLikelihoodMixin, GaussianPredictionMixin
from .._mixins._designs import GaussianDesigns
from ..base import SpatialModel
from ..panel._dynamic import _SDEMDynamic
from ..panel._re import RandomEffectsMixin
from ..priors import PanelSDEMDynamicPriors, PanelSDEMREPriors, SDEMPriors


class SDEM(
    GaussianDesigns,
    RandomEffectsMixin,
    _SDEMDynamic,
    GaussianPredictionMixin,
    GaussianLikelihoodMixin,
    SpatialModel,
):
    """Bayesian Spatial Durbin Error Model.

    Combines spatial lags of the regressors :math:`X` with a spatial
    autoregressive disturbance:

    .. math::
        y = X\\beta + WX\\theta + u,
        \\quad u = \\lambda Wu + \\varepsilon,
        \\quad \\varepsilon \\sim N(0, \\sigma^2 I).

    The sampled coefficient vector stacks the local and lagged-regressor
    blocks as :math:`[\\beta, \\theta]`. The likelihood includes the
    spatial Jacobian :math:`\\log|I - \\lambda W|`.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``. Requires
        ``data``. Intercept is included by default.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Dependent variable of shape ``(n,)``. Required in matrix mode.
    X : array-like or pandas.DataFrame, optional
        Design matrix. Required in matrix mode. DataFrame columns are
        preserved as feature names. A column of ones is added if it has no constant.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights of shape ``(n, n)``. Accepts a
        :class:`libpysal.graph.Graph` or any :class:`scipy.sparse`
        matrix. The legacy :class:`libpysal.weights.W` object is **not**
        accepted; pass ``w.sparse`` or ``libpysal.graph.Graph.from_W(w)``.
        Should be row-standardized; a :class:`UserWarning` is raised
        otherwise.
    priors : dict, optional
        Override default priors. Supported keys:

        - ``lam_lower`` (float, default -1.0): Lower bound of the
          Uniform prior on :math:`\\lambda`.
        - ``lam_upper`` (float, default 1.0): Upper bound of the
          Uniform prior on :math:`\\lambda`.
        - ``beta_mu``, ``beta_sigma`` (float or array, default Gelman et al.
          2008): Normal prior on :math:`[\\beta, \\theta]`, scaled to ``sd(y)`` and each column's sd.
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
    logdet_adapt : bool, default True
        Halfway through warmup, let the Gibbs sampler fit the log-determinant
        to where the chains have found the posterior rather than to the prior
        interval.  An interpolant on Cholesky or LU values (``"cheb"``,
        ``"aaa"``) is refit on that range, padded by ten warmup standard
        deviations; the window becomes the sampler's support, is recorded in
        ``idata.attrs["logdet_refit_window"]``, and a warning is raised if the
        retained draws reach an edge it introduced.  ``"aaa"`` also adds exact
        factorizations when the posterior lies near a singularity
        (``idata.attrs["logdet_aaa_nodes"]``).  ``"stochastic"`` grows its
        Hutchinson probes from 50 until the bias they leave in the posterior
        mean of the spatial parameter is expected to stay under half the
        run's own Monte Carlo error, ``1/sqrt(ESS)`` estimated in warmup: at
        most 1,000 probes up to 100,000 units, fewer beyond
        (``idata.attrs["logdet_probes"]``).
        ``False`` keeps the fit on the prior interval.
    robust : bool, default False
        If True, replace the Normal disturbance with Student-t. See
        *Robust regression* below.
    durbin_vars : list of str, optional
        Names of X columns to spatially lag. By default all
        non-constant columns are lagged. Pass a subset to restrict
        which variables receive a spatial lag, e.g.
        ``durbin_vars=["income", "density"]``.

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
        ``phi_upper``).  A dynamic
        panel takes no unit effects (Nickell 1981).
    centered : bool, default False
        With ``unit_effects="random"``, sample the effects centered under NUTS
        rather than as :math:`\\alpha_i = \\sigma_\\alpha z_i`; better when every
        unit has many observations.

    Notes
    -----
    Because the spatial autoregression enters only through the
    disturbance, direct effects equal :math:`\\beta` and indirect
    effects equal :math:`\\theta` (no global spillover multiplier).

    **Robust regression**

    When ``robust=True``, the spatially-filtered innovation is
    Student-t:

    .. math::

        \\varepsilon = (I - \\lambda W)(y - X\\beta - WX\\theta)
        \\sim t_\\nu(0, \\sigma^2 I)

    where :math:`\\nu` is a **fixed** hyperparameter set by ``priors={"nu": value}``
    (default 4, LeSage's ``rval``); larger values approach the Normal.  Values
    must exceed 2 so the variance exists.
    """

    _DESIGNS = {
        "static": {},
        "random": {
            "_priors_cls": PanelSDEMREPriors,
            "_gibbs_key": ("gaussian", "panel_re"),
        },
        "dynamic": {
            "_priors_cls": PanelSDEMDynamicPriors,
            "_jacobian_param": None,
            "_gibbs_key": None,
            "_likelihood": "",
            "_lee_yu": False,
        },
    }

    _priors_cls = SDEMPriors
    _jacobian_param: str | None = "lam"
    _has_wx_in_beta: bool = True
    _model_type: str = "sdem"
    _likelihood: str = "gaussian"
    _gibbs_key: tuple[str, str] | None = ("gaussian", "cross_section")

    def _compute_impacts_posterior_static(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute direct, indirect, and total effects for each posterior draw.

        For the SDEM model (no :math:`\\rho` on :math:`y`) the impacts are
        identical in form to SLX; the spatial error parameter :math:`\\lambda`
        does not affect the partial derivatives of :math:`y` w.r.t. :math:`X`:
        :math:`\\text{Direct}_k = \\beta_{1k} + \\beta_{2k}\\,
        \\overline{\\text{diag}}(W)`, :math:`\\text{Total}_k = \\beta_{1k}
        + \\beta_{2k}\\,\\overline{\\text{rowsum}}(W)`.

        Returns
        -------
        tuple of np.ndarray
            ``(direct_samples, indirect_samples, total_samples)``, each of
            shape ``(G, k_wx)``.
        """
        return self._slx_effects()

    # _fitted_mean_from_posterior inherited from SharedSpatialMethods
    # ([X, WX] @ beta via _has_wx_in_beta, no rho term since _jacobian_param="lam")
