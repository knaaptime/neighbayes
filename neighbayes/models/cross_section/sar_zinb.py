r"""Zero-inflated SAR negative binomial: the latent model.

Each part is a latent SAR propagating its own disturbance, a unit active when
its logistic utility is positive and its count then Poisson given the log-mean
(:mod:`._latent_two_part`).  Given time it is a panel; ``latent=False`` fits a
panel's reduced form (:mod:`..panel._zinb`).

Use this model when:
- The response is a non-negative integer count with excess zeros.
- You need spatial autocorrelation in both the zero part (activation) and the
  count part (intensity).
- The two processes may operate on different spatial scales
  (different W matrices).

References
----------
Lambert, D. (1992). Zero-inflated Poisson regression, with an
application to defects in manufacturing. *Technometrics* 34(1), 1–14.
"""

from __future__ import annotations

from .._mixins._designs import CountDesigns
from .._mixins._zero_part import ZeroPartMixin
from .._mixins._zinb import ZINBMixin
from ..base import SpatialModel
from ..panel._zinb import _ZINBPanel
from ..priors import PanelZINBPriors, SARZINBPriors
from ._latent_two_part import LatentZINBMixin


class SARZINB(
    CountDesigns, _ZINBPanel, ZeroPartMixin, LatentZINBMixin, ZINBMixin, SpatialModel
):
    """Bayesian zero-inflated SAR negative binomial, the latent model.

    Parameters
    ----------
    formula : str, optional
        Wilkinson-style formula for the **count** equation, e.g.
        ``"y ~ x1 + x2"``. Requires ``data``.
    data : pandas.DataFrame or geopandas.GeoDataFrame, optional
        Data source for formula mode.
    y : array-like, optional
        Non-negative integer counts of shape ``(n,)``. Required in
        matrix mode.
    X : array-like, optional
        Count covariate matrix of shape ``(n, k)``. Required in matrix
        mode.
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part covariate matrix of shape ``(n, p)``; a DataFrame's column
        names label ``beta_zero``. If ``None`` (and no ``formula_zero``),
        defaults to ``X`` (the same covariates in both parts).
    formula_zero : str, optional
        Right-hand side for the **zero** part, e.g. ``"~ z1 + z2"``,
        evaluated on ``data`` (formula mode). Alternative to ``X_zero``.
    W : libpysal.graph.Graph or scipy.sparse matrix
        Spatial weights for the **count** part, shape ``(n, n)`` (``N × N``
        in a panel).
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        Spatial weights for the **zero** part. If ``None``, uses ``W`` (the
        same weights in both parts).
    priors : dict, optional
        Override default priors. Supported keys:

        - ``beta_mu_zero``, ``beta_sigma_zero`` (float or array, default
          Gelman et al. 2008 on the logit scale, centered at even odds): Normal
          prior on ``beta_zero``.
        - ``rho_lower_zero``, ``rho_upper_zero`` (float, default -0.999 and
          0.999): bounds for ``rho_zero``.
        - ``beta_mu``, ``beta_sigma`` (float or array, default Gelman et al.
          2008 on the log scale, :func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): Normal prior on β, inputs centered,
          the centered intercept at scale 10, a numeric slope at
          ``2.5 / (2 sd(x_j))``.
        - ``rho_lower`` (float, default -0.999): Lower bound for ρ.
        - ``rho_upper`` (float, default 0.999): Upper bound for ρ.
        - ``alpha_sigma``, ``alpha_nu`` (float, default 2.5 and 3.0):
          Half-Student-t(ν, σ) prior on the NB dispersion α.
        - ``alpha_fixed`` (float, optional): hold α at this value instead;
          a large value (10-20 times the typical mean count) makes the count
          part essentially Poisson on the same exact sampler.

        See :class:`~neighbayes.models.priors.SARZINBPriors`.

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
        time, the model is a panel (:mod:`neighbayes.models.panel._zinb`),
        stacked by period, then unit, with structural zeros per period;
        ``X_zero`` may vary over time.  A panel's priors are
        :class:`~neighbayes.models.priors.PanelZINBPriors`.
    N, T : int, optional
        Matrix-mode panel: the numbers of units and periods.
    unit_effects : {None, "random"}, default None
        A panel's random unit effects, inside the count filter.  The zero
        part has none: a unit effect there would compete with the zero
        process for the same information.
    time_effects : bool, default False
        A panel's fixed time effects in the count part (add period dummies to
        ``X_zero`` for period effects in the zero part).
    mundlak : bool, default False
        Add the unit means of the time-varying columns to a panel's count
        design.  Needs unit effects.
    latent : bool, default True
        ``False`` fits a panel's reduced form, whose filters propagate the
        covariates only.  In the latent model each part is a latent SAR propagating its own disturbance, a
        unit active when its logistic utility is positive and its count then
        Poisson given the log-mean
        (:mod:`neighbayes.samplers.two_part_latent`).  As a panel its count
        part takes the effects above inside its filter, its zero part none.

    Notes
    -----
    ``fit()`` runs a Gibbs sampler; the latent model has no NUTS path.

    ``activation_probabilities``, ``zero_attribution`` and the fitted means are
    posterior expectations averaged over draws; ``posterior_predictive``
    simulates ``d ~ Bern(π)``, ``y = d · NB``.
    """

    _DESIGNS = {
        "latent": {},
        "panel": {"_priors_cls": PanelZINBPriors, "_gibbs_key": ("zinb", "panel")},
    }
    _zero_part = True
    _latent_panel = True

    _spatial_params: tuple[str, ...] = ("rho", "rho_zero")
    _model_type: str = "zinb_sar"
    _gibbs_key: tuple[str, str] | None = ("zinb_latent", "cross_section")
    _priors_cls = SARZINBPriors
