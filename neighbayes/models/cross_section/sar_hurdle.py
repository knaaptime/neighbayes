r"""SAR hurdle negative binomial: the latent model.

Each part is a latent SAR propagating its own disturbance, a count positive when
its logistic utility is and then Poisson given the log-mean, truncated at zero
(:mod:`._latent_two_part`).  Given time it is a panel; ``latent=False`` fits a
panel's reduced form (:mod:`..panel._hurdle`).

A hurdle separates *whether* a count is positive from *how large* it is when it
is.  Unlike a zero-inflated model it has no latent allocation: the zero part is
a spatial logit on the observed ``d = 1(y > 0)`` and the count part a
zero-truncated spatial count on the positive counts, so both are identified from
observed data even when the counts are sparse.
"""

from __future__ import annotations

from .._mixins._designs import CountDesigns
from .._mixins._hurdle import HurdleMixin
from .._mixins._zero_part import ZeroPartMixin
from ..base import SpatialModel
from ..panel._hurdle import _HurdlePanel
from ..priors import PanelHurdlePriors, SARHurdlePriors
from ._latent_two_part import LatentHurdleMixin


class SARHurdleNegBin(
    CountDesigns,
    _HurdlePanel,
    ZeroPartMixin,
    LatentHurdleMixin,
    HurdleMixin,
    SpatialModel,
):
    """Bayesian SAR hurdle NB2, the latent model.

    Parameters
    ----------
    formula : str, optional
        Count-part formula, e.g. ``"y ~ x1 + x2"``. Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Non-negative integer counts of shape ``(n,)`` (matrix mode).
    X : array-like, optional
        Count-part design of shape ``(n, k)`` (matrix mode).
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part design of shape ``(n, p)``; a DataFrame's column names
        label ``beta_zero``.  Default: ``X``.
    formula_zero : str, optional
        Zero-part right-hand side, e.g. ``"~ z1 + z2"`` (formula mode).
    W : libpysal.graph.Graph or scipy.sparse matrix
        Count-part weights, ``n × n`` (``N × N`` in a panel).
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        Zero-part weights. Default: ``W``.
    priors : dict, optional
        ``beta_mu``/``beta_sigma`` (default Gelman et al. 2008 on the log
        scale), ``beta_mu_zero``/``beta_sigma_zero`` (the same on the logit
        scale), ``rho_lower``/``rho_upper``,
        ``rho_lower_zero``/``rho_upper_zero``,
        ``alpha_sigma``/``alpha_nu`` and ``alpha_fixed``.  See
        :class:`~neighbayes.models.priors.SARHurdlePriors`.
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
        time, the model is a panel (:mod:`neighbayes.models.panel._hurdle`),
        stacked by period, then unit.  A panel's priors are
        :class:`~neighbayes.models.priors.PanelHurdlePriors`.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods.
    unit_effects : {None, "random"}, default None
        A panel's random unit effects in **both** parts, each inside its own
        filter.  In the zero part a unit effect absorbs each unit's baseline
        chance of a positive count, so ``beta_zero`` is identified from
        within-unit switches between zero and positive periods.
    time_effects : bool, default False
        A panel's fixed time effects in both parts.
    mundlak : bool, default False
        Add the unit means of the time-varying columns to both of a panel's
        designs.  Needs unit effects.
    latent : bool, default True
        ``False`` fits a panel's reduced form, whose filters propagate the
        covariates and effects only.  In the latent model each part is a latent SAR propagating its own disturbance, a
        count positive when its logistic utility is, and then Poisson given
        the log-mean, truncated at zero
        (:mod:`neighbayes.samplers.two_part_latent`).  As a panel both parts
        take the effects above, each inside its own filter.

    Notes
    -----
    ``fit()`` runs a Gibbs sampler; the latent model has no NUTS path.

    The zero part is ``impacts(equation="zero")``, with parameters
    ``beta_zero`` and ``rho_zero``; :meth:`activation_probabilities` gives
    ``P(y > 0)``, :meth:`positive_mean` ``E[y | y > 0]``.
    """

    _DESIGNS = {
        "latent": {},
        "panel": {
            "_priors_cls": PanelHurdlePriors,
            "_gibbs_key": ("hurdle", "panel"),
        },
    }
    _zero_part = True
    _latent_panel = True
    _needs_positive = True

    _spatial_params: tuple[str, ...] = ("rho", "rho_zero")
    _model_type: str = "hurdle_sar"
    _gibbs_key: tuple[str, str] | None = ("hurdle_latent", "cross_section")
    _priors_cls = SARHurdlePriors
