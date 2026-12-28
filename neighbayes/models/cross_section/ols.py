"""Bayesian OLS (non-spatial) cross-sectional regression model.

y = X @ beta + epsilon,  epsilon ~ N(0, sigma^2 I)

This model contains no spatial structure of its own.  It is the natural
baseline from which Bayesian spatial specification tests are run to
determine which spatial model — SAR, SEM, SLX, etc. — is most appropriate.
W is optional at construction time.
"""

from __future__ import annotations

import numpy as np

from .._mixins import GaussianLikelihoodMixin, GaussianPredictionMixin
from .._mixins._designs import GaussianDesigns
from ..base import SpatialModel
from ..panel._dynamic import _OLSDynamic
from ..panel._re import RandomEffectsMixin
from ..priors import OLSPriors, PanelOLSDynamicPriors, PanelOLSREPriors


class OLS(
    GaussianDesigns,
    RandomEffectsMixin,
    _OLSDynamic,
    GaussianPredictionMixin,
    GaussianLikelihoodMixin,
    SpatialModel,
):
    """Bayesian ordinary least squares cross-sectional regression.

    .. math::
        y = X\\beta + \\varepsilon, \\quad \\varepsilon \\sim N(0, \\sigma^2 I)

    This model places diffuse Normal priors on the coefficient vector
    :math:`\\beta` and a HalfNormal prior on the noise standard deviation
    :math:`\\sigma`.

    ``W`` is **optional**.  If supplied, Bayesian LM tests can be run on
    the OLS posterior to guide model selection.

    **Robust regression**

    When ``robust=True``, the error distribution is changed from Normal
    to Student-t, yielding a model that is robust to heavy-tailed outliers:

    .. math::

        \\varepsilon \\sim t_\\nu(0, \\sigma^2 I)

    where :math:`\\nu` is a **fixed** hyperparameter set by ``priors={"nu": value}``
    (default 4, LeSage's ``rval``); larger values approach the Normal.  Values
    must exceed 2 so the variance exists.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula string, e.g. ``"price ~ poverty + income"``.
        If provided, ``data`` must also be supplied.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source when using formula mode.
    y : array-like, optional
        Dependent variable of shape ``(n,)``.  Required in matrix mode.
    X : array-like or pandas.DataFrame, optional
        Predictor matrix.  Required in matrix mode. A column of ones is added if it has
        no constant.
    W : libpysal.graph.Graph or scipy.sparse matrix, optional
        Spatial weights matrix of shape ``(n, n)``.  Not used during
        estimation; required for Bayesian LM specification tests.
    priors : dict, optional
        Override default priors.  Supported keys:

        - ``beta_mu`` (array or float, optional): Prior mean for
          :math:`\beta`.
        - ``beta_sigma`` (array or float, optional): Prior std for
          :math:`\beta`. Both default to the Normal form of Gelman et al.'s
          (2008) prior (:func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): inputs centered, the outcome scaled by
          ``2 * sd(y)``, a numeric slope at scale ``2.5 * 2 sd(y) / (2 sd(x_j))``,
          the centered intercept at ``10 * 2 sd(y)`` about ``mean(y)``.
        - ``sigma2_alpha`` (float, default 2.0): Shape of the
          InverseGamma prior on :math:`\\sigma^2`.
        - ``sigma2_beta`` (float, default ``Var(y)``, or the variance of
          ``y`` within units beside random unit effects): Scale of the
          InverseGamma prior on :math:`\\sigma^2`.
        - ``nu`` (float, default 4.0): Fixed Student-t degrees of
          freedom (only used when ``robust=True``).

    robust : bool, default False
        If True, use a Student-t error distribution instead of Normal.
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
        spatial lags (``W_{x}_mean``).  Impacts leave them out.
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
    """

    _DESIGNS = {
        "static": {},
        "random": {
            "_priors_cls": PanelOLSREPriors,
            "_gibbs_key": ("gaussian", "panel_re"),
        },
        "dynamic": {
            "_priors_cls": PanelOLSDynamicPriors,
            "_likelihood": "",
            "_lee_yu": False,
        },
    }

    _priors_cls = OLSPriors
    _jacobian_param: str | None = None
    _has_wx_in_beta: bool = False
    _model_type: str = "ols"
    _likelihood: str = "gaussian"  # NUTS-only but for random effects

    def _compute_impacts_posterior_static(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The coefficients as direct effects in a panel; none in a cross-section.

        Raises
        ------
        NotImplementedError
            For a cross-section, which has no spatial lag structure; use the
            Bayesian LM diagnostics instead.
        """
        if self._is_panel:
            # A panel OLS reports its coefficients as direct effects.
            return self._sem_effects()
        raise NotImplementedError(
            "OLS has no spatial lag structure and therefore no impacts. "
            "Use Bayesian LM diagnostics to assess which spatial model "
            "is appropriate, then refit with SAR, SEM, SLX, SDM, or SDEM."
        )
