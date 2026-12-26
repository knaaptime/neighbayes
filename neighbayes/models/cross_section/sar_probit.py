r"""SAR probit: the latent SAR.

.. math::

    y_i = \mathbf 1\{y^*_i > 0\}, \qquad
    y^* = (I - \rho W)^{-1}(X\beta + \varepsilon), \qquad
    \varepsilon_i \sim N(0, 1)

The textbook SAR probit (McMillen 1992; LeSage and Pace 2009, §10.1): the
multiplier propagates the probit's own disturbance, so :math:`\rho = 0` is the
probit and the probit's normalization fixes the disturbance's scale, with no
parameter pinned.
"""

from __future__ import annotations

import numpy as np

from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import BinaryDesigns
from ..base import SpatialModel
from ..priors import SARProbitPriors
from ._latent_binary import LatentProbitMixin


class SARProbit(
    BinaryDesigns,
    LatentProbitMixin,
    CountPanelFEMixin,
    SpatialModel,
):
    r"""Bayesian SAR probit, the latent SAR.

    .. math::

        y_i = \mathbb 1\{y^*_i > 0\}, \qquad
        (I - \rho W) y^* = X\beta + \varepsilon, \qquad
        \varepsilon_i \sim N(0, 1).

    The sweep draws the latent utilities (Albert & Chib 1993), :math:`\rho`
    with :math:`\beta` integrated out, then :math:`\beta`, on JAX by default,
    the utilities by color class, or with ``backend="numpy"`` one at a time.
    There is no NUTS path, the likelihood being an orthant probability.

    As a panel (``time_col`` or ``T``) the latent SAR is
    :math:`(I - \rho W) y^*_t = X_t\beta + c + \varepsilon_t`, sampled on the
    NumPy backend.  ``unit_effects="random"`` draws the unit effects
    :math:`c` independently; ``unit_effects="spatial"`` gives them a SAR of
    their own, :math:`c - \mu = \lambda W (c - \mu) + u` (``unit_effect_lam``).
    ``mundlak=True`` adds the unit means of the time-varying covariates,
    ``mundlak="durbin"`` their spatial lag as well, so that the effects may
    follow the covariates.  With both repairs, ``unit_effects="spatial"`` and
    ``mundlak="durbin"``, the effects are correlated with the covariates and
    with each other across space.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula, e.g. ``"y ~ x1 + x2"``.  Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Binary dependent variable (0/1) of shape ``(n,)`` (matrix mode).
    X : array-like or pandas.DataFrame, optional
        Design matrix (matrix mode).
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights of shape ``(n, n)``.
    priors : dict or SARProbitPriors, optional
        ``rho_lower``, ``rho_upper`` (default -0.999, 0.999): the Uniform
        prior on :math:`\rho`; ``beta_mu``, ``beta_sigma`` (default Gelman et
        al. 2008 on the probit scale, :func:`~neighbayes.models._base._shared.gelman_default_beta_cov`: inputs centered, the centered
        intercept at scale ``10 / 1.6``, a numeric slope at
        ``(2.5 / 1.6) / (2 sd(x_j))``).
    logdet_method, logdet_decomp
        As for :class:`~neighbayes.models.SAR`.
    unit_effects : {None, "random", "spatial"}, optional
        A panel's unit effects: independent, or with a SAR of their own.
    time_effects : bool, default False
        A panel's period effects, ``time_effect``.
    mundlak : {False, True, "durbin"}, default False
        A panel's Mundlak terms: the unit means of the time-varying columns
        (``{x}_mean``), and with ``"durbin"`` their spatial lag
        (``W_{x}_mean``).  Needs unit effects.  Impacts leave them out.

    Notes
    -----
    Impacts are on the latent index (``scale="index"``), as for the Gaussian
    SAR, or on :math:`P(y_i = 1)` (``scale="probability"``), whose derivative
    carries the density of the propagated disturbance at the threshold;
    :meth:`fitted_probabilities` simulates the utilities, whose marginal
    variances the multiplier makes unequal.
    """

    _spatial_params: tuple[str, ...] = ("rho",)
    _lag_terms: tuple[str, ...] = ("Wy",)
    _jacobian_param: str | None = "rho"
    _gibbs_class: str | None = None  # Gibbs-only, no NUTS
    _model_type: str = "sar_probit"
    _gibbs_key: tuple[str, str] | None = ("binary_latent", "cross_section")
    _priors_cls = SARProbitPriors
    _DESIGNS = {"latent": {}}
    _latent_process = "sar"
    _binary_panel = True

    def _compute_impacts_posterior(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Impacts on the latent index for each draw."""
        return self._sar_effects()
