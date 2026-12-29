r"""SEM probit.

.. math::

    y_i = \mathbf 1\{y^*_i > 0\}, \qquad
    y^* = X\beta + (I - \lambda W)^{-1}\varepsilon, \qquad
    \varepsilon_i \sim N(0, 1)

The error process carries the probit's own disturbance, so :math:`\lambda = 0`
is the probit, and the GLM suite's ``LM-Error`` is this model's score test.
"""

from __future__ import annotations

import numpy as np

from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import BinaryDesigns
from ..base import SpatialModel
from ..priors import SEMProbitPriors
from ._spatial_binary import SpatialProbitMixin


class SEMProbit(
    BinaryDesigns,
    SpatialProbitMixin,
    CountPanelFEMixin,
    SpatialModel,
):
    r"""Bayesian SEM probit.

    .. math::

        y_i = \mathbb 1\{y^*_i > 0\}, \qquad
        (I - \lambda W)(y^* - X\beta) = \varepsilon, \qquad
        \varepsilon_i \sim N(0, 1).

    The sweep draws the latent utilities (Albert & Chib 1993), :math:`\lambda`
    with :math:`\beta` integrated out, then :math:`\beta`, on JAX by default,
    or with ``backend="numpy"`` compiled on the CPU.  There is no NUTS path, the
    likelihood being an orthant probability.

    As a panel (``time_col`` or ``T``) the SEM is
    :math:`y^*_t = X_t\beta + c + u_t`, :math:`u_t = \lambda W u_t +
    \varepsilon_t`.  ``unit_effects="random"`` draws the unit effects :math:`c`
    independently; ``unit_effects="spatial"`` gives them a SAR of their own,
    :math:`c - \mu = \lambda_c W (c - \mu) + v` (``unit_effect_lam``).
    ``mundlak=True`` adds the unit means of the time-varying covariates,
    ``mundlak="durbin"`` their spatial lag as well, so that the effects may
    follow the covariates.  ``unit_effects="double"`` is ``"spatial"`` with
    ``mundlak="durbin"``: effects correlated with the covariates and with each
    other across space.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``.  Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Binary dependent variable (0/1) of shape ``(n,)`` (matrix mode).
    X : array-like or pandas.DataFrame, optional
        Design matrix (matrix mode). A column of ones is added if it has no constant.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights of shape ``(n, n)``.
    priors : dict or SEMProbitPriors, optional
        ``lam_lower``, ``lam_upper`` (default -0.999, 0.999): the Uniform prior
        on :math:`\lambda`; ``beta_mu``, ``beta_sigma`` (default Gelman et al.
        2008 on the probit scale).  A panel takes
        :class:`~neighbayes.models.priors.PanelSEMBinaryPriors`.
    logdet_method, logdet_decomp
        As for :class:`~neighbayes.models.SEM`.
    unit_effects : {None, "random", "spatial", "double"}, optional
        A panel's unit effects: independent, with a SAR of their own, or with
        that SAR and ``mundlak="durbin"``.
    time_effects : bool, default False
        A panel's period effects, ``time_effect``.
    mundlak : {False, True, "durbin"}, default False
        A panel's Mundlak terms: the unit means of the time-varying columns
        (``{x}_mean``), and with ``"durbin"`` their spatial lag
        (``W_{x}_mean``).  Needs unit effects.  Impacts leave them out.

    Notes
    -----
    Impacts are :math:`\beta` on the latent index (the SEM has no spillovers),
    or on :math:`P(y_i = 1)` with ``scale="probability"``;
    :meth:`fitted_probabilities` simulates the utilities, whose marginal
    variances the multiplier makes unequal.
    """

    _priors_cls = SEMProbitPriors
    _jacobian_param: str | None = "lam"
    _model_type: str = "sem_probit"
    _gibbs_key: tuple[str, str] | None = ("binary", "cross_section")
    _has_panel = True

    def _compute_impacts_posterior(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Direct effects ``beta`` on the latent index; no indirect effects."""
        return self._sem_effects()
