"""Typed prior containers for :mod:`neighbayes.models`.

Each model family declares its supported priors via a frozen dataclass.  The
dataclass serves two purposes:

* **Validation.** Constructing :class:`SARPriors` with an unknown keyword
  raises :class:`TypeError`, so typos like ``rho_lo=-1`` fail fast at model
  construction instead of being silently ignored deep inside
  ``_build_pymc_model``.
* **Discoverability.** Users get IDE autocomplete + type checking on the
  supported keys and their defaults.

The user-facing ``priors=...`` argument on every model still accepts a plain
``dict``; the model's ``__init__`` calls :func:`resolve_priors` to coerce
``dict | Priors | None`` into the canonical dataclass and rejects unknown
keys with a helpful error.

Example
-------

>>> from neighbayes.models import SAR
>>> from neighbayes.models.priors import SARPriors
>>> SAR(y=y, X=X, W=W, priors=SARPriors(rho_lower=0.0))           # typed form
>>> SAR(y=y, X=X, W=W, priors={"rho_lower": 0.0})                  # dict form

Class hierarchy
---------------

Two independent families live here:

* **User-facing model priors** — validated hyperparameter containers passed
  as ``priors=...`` to model constructors.  ``BasePriors`` (cross-section)
  and ``PanelBasePriors`` (panel) hold the common Gaussian-family keys;
  each model subclass narrows or extends them (``SARPriors``,
  ``SEMPriors``, ``TobitPriors``, ``SARProbitPriors``, flow/panel/dynamic
  variants, ...).  These are pinned by
  ``tests/test_models/test_priors_defaults_pin.py``.

* **Internal Gibbs-sampler structs** — resolved-hyperparameter containers
  the numpy/JAX kernels consume (``GibbsBasePriors`` →
  ``GaussianGibbsPriors`` / ``BinaryGibbsPriors`` / ``REGibbsPriors``;
  standalone ``GibbsPriors``, ``NegBinGibbsPriors``,
  ``CountGibbsPriors``).  Models build these internally in
  ``_fit_gibbs``; they are not part of the user-facing ``priors=`` API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Type, Union

import numpy as np

# ---------------------------------------------------------------------------
# Cross-sectional dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasePriors:
    """Priors shared by every cross-sectional model.

    Attributes
    ----------
    beta_mu, beta_sigma
        Normal prior on regression coefficients.  Both default to ``None``,
        which means the model resolves the Normal form of Gelman et al.'s
        (2008) default at construction (:func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): every input centered, a numeric
        input's coefficient at scale ``2.5 u / (2 sd(x_j))``, a binary input's
        at ``2.5 u / |b - a|``, and the centered intercept, the linear predictor
        at average inputs, at ``10 u`` about ``mean(y)`` (identity link) or 0,
        with ``u = 2 sd(y)`` for an identity link, 1 for log and logit, 1/1.6
        for probit.  On the design's own coefficients that prior correlates
        the intercept with each slope through its input's mean.

        Either field may be set explicitly as a scalar (broadcast to all
        coefficients) or as a vector of length ``p`` matching the design
        matrix used by ``beta``.  Setting these to large finite values
        (e.g. ``beta_sigma = 1e6``) reproduces the legacy near-improper
        prior but is not recommended — it produces Bartlett-Lindley
        penalties of tens of nats in Bayes-factor model comparison and
        causes posterior-sampling problems on collinear designs.
    sigma2_alpha, sigma2_beta
        Inverse-gamma prior on the observation-noise variance σ²:
        ``σ² ~ InverseGamma(sigma2_alpha, sigma2_beta)``.  Used by the
        Gaussian models (OLS, SAR, SEM, SDM, SDEM) for **both** NUTS and
        Gibbs paths so that posteriors agree exactly.  Following LeSage
        (2009) the conjugate Inv-Γ keeps the σ² Gibbs block in closed
        form.  Default ``alpha=2.0`` gives a finite-mean weakly
        informative prior; if ``sigma2_beta`` is ``None`` the model
        resolves it to ``Var(y)`` at construction so the prior mean is
        scale-aware (~ Var(y)).  Beside random unit effects it resolves to
        the variance of ``y`` within units, which leaves the effects' own
        variance out, as in :class:`MultilevelPriors`.
    nu
        Student-t degrees of freedom used when ``robust=True``.  Following
        LeSage (2009) this is a **fixed** hyperparameter rather than a
        sampled quantity, which keeps the NUTS and Gibbs paths targeting the
        same posterior.  The default of 4 matches LeSage's ``rval`` and gives
        genuinely fat tails; large values (≳ 30) approach the Normal.

    References
    ----------
    Gelman, A., Jakulin, A., Pittau, M. G., & Su, Y.-S. (2008).
    *A weakly informative default prior distribution for logistic and
    other regression models.* Annals of Applied Statistics, 2(4), 1360-1383.
    """

    beta_mu: float | Any = None
    beta_sigma: float | Any = None
    sigma2_alpha: float = 2.0
    sigma2_beta: float | None = None
    nu: float = 4.0  # Student-t df when robust=True; LeSage's rval.


@dataclass(frozen=True)
class OLSPriors(BasePriors):
    """Priors for :class:`neighbayes.models.OLS`."""


@dataclass(frozen=True)
class SLXPriors(BasePriors):
    """Priors for :class:`neighbayes.models.SLX`."""


@dataclass(frozen=True)
class SARPriors(BasePriors):
    """Priors for :class:`neighbayes.models.SAR`.

    Adds bounds on the spatial autoregressive parameter ``rho``.
    """

    rho_lower: float = -1.0
    rho_upper: float = 1.0


@dataclass(frozen=True)
class SEMPriors(BasePriors):
    """Priors for :class:`neighbayes.models.SEM`.

    Adds bounds on the spatial error parameter ``lam``.
    """

    lam_lower: float = -1.0
    lam_upper: float = 1.0


@dataclass(frozen=True)
class SDMPriors(SARPriors):
    """Priors for :class:`neighbayes.models.SDM` (lag + WX)."""


@dataclass(frozen=True)
class SDEMPriors(SEMPriors):
    """Priors for :class:`neighbayes.models.SDEM` (SLX + spatial error)."""


@dataclass(frozen=True)
class NegBinPriors(BasePriors):
    """Priors for :class:`neighbayes.models.NegBin`.

    Adds overdispersion parameters for the NB2 likelihood: a
    Half-Student-t(``alpha_nu``, ``alpha_sigma``) prior on α, or
    ``alpha_fixed`` to hold α at a value.  A large fixed α (say 10-20 times
    the typical mean count) makes the NB a Poisson stand-in that keeps the
    exact Pólya–Gamma sampler; very large values (≳ 1000) mix poorly.
    """

    alpha_sigma: float = 2.5
    alpha_nu: float = 3.0
    alpha_fixed: float | None = None


@dataclass(frozen=True)
class SARNegBinPriors(SARPriors, NegBinPriors):
    """Priors for :class:`neighbayes.models.SARNegBin`.

    Combines SAR spatial bounds with NB overdispersion parameters.
    """


@dataclass(frozen=True)
class SEMNegBinPriors(SEMPriors, NegBinPriors):
    """Priors for :class:`neighbayes.models.SEMNegBin` and :class:`SDEMNegBin`.

    Combines SEM spatial bounds with NB overdispersion parameters.
    """


@dataclass(frozen=True)
class SARZINBPriors(NegBinPriors):
    """Priors for :class:`neighbayes.models.SARZINB` and the ZINB panels.

    Attributes
    ----------
    beta_mu_zero, beta_sigma_zero
        Normal prior on the zero part's coefficients; default Gelman et al.
        (2008) on the logit scale, centered at even odds.
    rho_lower, rho_upper, rho_lower_zero, rho_upper_zero
        Uniform bounds on the count and zero parts' ρ; default the stability
        bounds of the weights.
    alpha_sigma, alpha_nu, alpha_fixed
        The NB dispersion, as :class:`NegBinPriors`.
    """

    beta_mu_zero: float | Any = None
    beta_sigma_zero: float | Any = None
    rho_lower: float | None = None
    rho_upper: float | None = None
    rho_lower_zero: float | None = None
    rho_upper_zero: float | None = None


@dataclass(frozen=True)
class SARHurdlePriors(NegBinPriors):
    """Priors for :class:`neighbayes.models.SARHurdleNegBin`.

    Attributes
    ----------
    beta_mu, beta_sigma
        Normal prior on the count coefficients β; default Gelman et al. (2008)
        on the log scale, centered at 0 at average inputs.
    beta_mu_zero, beta_sigma_zero
        Normal prior on the zero part's coefficients; default Gelman et al.
        (2008) on the logit scale, centered at even odds.
    rho_lower, rho_upper, rho_lower_zero, rho_upper_zero
        Uniform bounds on the count and zero parts' ρ; default the stability
        bounds of the weights.
    alpha_sigma, alpha_nu, alpha_fixed
        The NB dispersion of the truncated count, as :class:`NegBinPriors`.
    """

    beta_mu_zero: float | Any = None
    beta_sigma_zero: float | Any = None
    rho_lower: float | None = None
    rho_upper: float | None = None
    rho_lower_zero: float | None = None
    rho_upper_zero: float | None = None


@dataclass(frozen=True)
class MultilevelPriors(BasePriors):
    r"""Priors for :class:`neighbayes.models.Multilevel`.

    Attributes
    ----------
    beta_mu, beta_sigma
        Normal prior on the units' coefficients :math:`\beta_0`; default
        Gelman et al. (2008).
    sigma2_alpha, sigma2_beta
        :math:`\sigma_0^2 \sim \text{Inv-}\Gamma`, the data-informed prior
        of the single-level models (LeSage).  ``sigma2_beta`` defaults to the
        pooled variance of ``y`` within level-1 groups, the units' share of
        ``Var(y)``: ``Var(y)`` itself also counts the upper levels' variance,
        and the prior shifts the posterior mean of :math:`\sigma_0^2` by about
        ``2 * sigma2_beta / n``, which with strong upper levels was several
        posterior standard deviations.
    rho_lower, rho_upper
        Uniform bounds on every level's autoregressive parameter (ρ or λ);
        default each graph's stability bounds, ``(-1, 1)`` when
        row-standardized.
    sigma_nu, sigma_scale
        Half-t prior on each upper level's innovation sd,
        :math:`\sigma_\ell \sim \text{half-}t_\nu(0, A)`.  ``sigma_scale``
        (``A``) defaults to ``sd(y)``: every level's effects are in the
        outcome's units.  ``nu = 3`` regularizes more than the half-Cauchy
        when a level has few groups (a few dozen states, say).  NUTS and
        Gibbs use the same prior.
    level_beta_mu, level_beta_sigma
        Overrides of the Normal prior on an upper level's coefficients,
        keyed by level number or name, e.g. ``{"county": 1.0}``.  The
        default is Gelman et al. (2008) with the outcome's scale and each
        level's covariates.
    """

    rho_lower: float | None = None
    rho_upper: float | None = None
    sigma_nu: float = 3.0
    sigma_scale: float | None = None
    level_beta_mu: dict | None = None
    level_beta_sigma: dict | None = None


# ---------------------------------------------------------------------------
# Tobit / probit dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SARTobitPriors(SARPriors):
    """Priors for :class:`neighbayes.models.SARTobit`.

    The same priors as :class:`SARPriors`: Gelman et al. (2008) on
    ``beta`` and ``IG(2, Var y)`` on ``sigma**2``.  The censored latent
    values carry a flat prior on their gap below the threshold, so the
    regression density alone defines their distribution and integrating
    them out gives the censored likelihood exactly.
    """


@dataclass(frozen=True)
class SEMTobitPriors(SEMPriors):
    """Priors for :class:`neighbayes.models.SEMTobit`."""


@dataclass(frozen=True)
class SDMTobitPriors(SDMPriors):
    """Priors for :class:`neighbayes.models.SDMTobit`."""


@dataclass(frozen=True)
class SARLogitPriors:
    """Priors for :class:`neighbayes.models.SARLogit`.

    There is no ``sigma`` parameter because the logit link absorbs the noise
    scale.
    """

    rho_lower: float = -0.999
    rho_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None


@dataclass(frozen=True)
class SEMLogitPriors:
    """Priors for :class:`neighbayes.models.SEMLogit`.

    :class:`SARLogitPriors` with the bounds on the spatial error parameter
    ``lam`` in place of ``rho``'s.
    """

    lam_lower: float = -0.999
    lam_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None


@dataclass(frozen=True)
class SARProbitPriors:
    """Priors for :class:`neighbayes.models.SARProbit`.

    :class:`SARLogitPriors` on the probit scale: the probit link fixes the
    disturbance's scale, so there is no ``sigma``.
    """

    rho_lower: float = -0.999
    rho_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None


# Alias — the non-spatial Probit model uses the same prior structure.
ProbitPriors = SARProbitPriors


@dataclass(frozen=True)
class PanelBinaryPriors:
    """Priors for the SAR probit and logit panels (:class:`neighbayes.models.SARProbit`, :class:`neighbayes.models.SARLogit`).

    The cross-section's ``rho`` bounds and ``beta`` prior, plus the effects':

    Attributes
    ----------
    time_effect_mu, time_effect_sigma
        Normal prior on each period effect on the latent index; the mean
        defaults to zero beside unit effects (a shift from the baseline
        period) and to the link's quantile of ``mean(y)`` without them.
    unit_effect_mu
        Mean of the unit effects: 0 when the design keeps an intercept (it
        carries the level), else the link's quantile of ``mean(y)``.
    unit_effect_sd_scale
        Scale of the half-Student-t(3) prior on the effects' sd (the
        innovations' sd under ``unit_effects="spatial"``).  Default 1.

    Spatially correlated effects' ``lam`` is uniform on the ``rho`` bounds.
    """

    rho_lower: float = -0.999
    rho_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None
    time_effect_mu: float | None = None
    time_effect_sigma: float = 2.5
    unit_effect_mu: float | None = None
    unit_effect_sd_scale: float = 1.0


@dataclass(frozen=True)
class PanelSEMBinaryPriors:
    """Priors for the SEM probit and logit panels (:class:`neighbayes.models.SEMProbit`, :class:`neighbayes.models.SEMLogit`).

    :class:`PanelBinaryPriors` with the bounds on the spatial error parameter
    ``lam`` in place of ``rho``'s.
    """

    lam_lower: float = -0.999
    lam_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None
    time_effect_mu: float | None = None
    time_effect_sigma: float = 2.5
    unit_effect_mu: float | None = None
    unit_effect_sd_scale: float = 1.0


@dataclass(frozen=True)
class SEMProbitPriors:
    """Priors for :class:`neighbayes.models.SEMProbit`.

    :class:`SARProbitPriors` with the bounds on the spatial error parameter
    ``lam`` in place of ``rho``'s.
    """

    lam_lower: float = -0.999
    lam_upper: float = 0.999
    beta_mu: float | Any = None  # Gelman et al. (2008), link scale
    beta_sigma: float | Any = None


# ---------------------------------------------------------------------------
# Resolution helper
# ---------------------------------------------------------------------------


PriorsLike = Union[
    Mapping[str, Any],
    BasePriors,
    "SARProbitPriors",
    "SEMProbitPriors",
    "PanelBinaryPriors",
    "PanelSEMBinaryPriors",
    "SARLogitPriors",
    "SEMLogitPriors",
    None,
]


def resolve_priors(
    priors: PriorsLike,
    priors_cls: Type[Any],
) -> Any:
    """Coerce a user-supplied ``priors`` argument to a dataclass instance.

    Parameters
    ----------
    priors
        Either ``None`` (use defaults), a :class:`dict` of overrides, or an
        already-constructed priors dataclass.
    priors_cls
        The dataclass type expected by the model.  Used to validate keys
        and to build the result when ``priors`` is ``None`` or a ``dict``.

    Returns
    -------
    An instance of ``priors_cls``.

    Raises
    ------
    TypeError
        If ``priors`` is a dict containing keys that are not defined on
        ``priors_cls``, or if ``priors`` is a dataclass of an incompatible
        type.
    """
    if priors is None:
        return priors_cls()
    if isinstance(priors, priors_cls):
        return priors
    if isinstance(priors, Mapping):
        allowed = {f.name for f in fields(priors_cls)}
        unknown = set(priors) - allowed
        if unknown:
            raise TypeError(
                f"Unknown prior key(s) for {priors_cls.__name__}: "
                f"{sorted(unknown)}. Allowed keys: {sorted(allowed)}."
            )
        return priors_cls(**dict(priors))
    raise TypeError(
        f"priors must be None, a dict, or a {priors_cls.__name__} instance; "
        f"got {type(priors).__name__}."
    )


def priors_as_dict(priors: Any) -> dict[str, Any]:
    """Return a plain ``dict`` view of a priors dataclass.

    Provided so that existing model code that relies on ``self.priors.get(...)``
    continues to function unchanged while migration to typed access proceeds.

    Fields whose value is ``None`` are omitted so that ``dict.get(key, default)``
    falls through to the caller-supplied default (e.g. a data-driven prior scale
    computed from ``y``).
    """
    return {k: v for k, v in asdict(priors).items() if v is not None}


# ---------------------------------------------------------------------------
# Panel dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelBasePriors:
    """Priors shared by every panel model.

    Attributes
    ----------
    beta_mu, beta_sigma
        Normal prior on regression coefficients.  Both default to
        ``None``, which means the model resolves a weakly-informative,
        data-scaled Gelman et al. (2008) prior at construction (see
        :class:`BasePriors` for the formula).
    sigma2_alpha, sigma2_beta
        Inverse-gamma prior on the observation-noise variance
        :math:`\\sigma^2`.  Default ``alpha=2.0``; ``sigma2_beta`` defaults
        to ``Var(y)`` when ``None``, or beside random unit effects to the
        variance of ``y`` within units.
    nu
        Student-t degrees of freedom used when ``robust=True``.  Fixed
        rather than sampled; see :class:`BasePriors`.
    """

    beta_mu: float | Any = None
    beta_sigma: float | Any = None
    sigma2_alpha: float = 2.0
    sigma2_beta: float | None = None
    nu: float = 4.0  # Student-t df when robust=True; LeSage's rval.


@dataclass(frozen=True)
class PanelOLSPriors(PanelBasePriors):
    """The base of :class:`PanelOLSREPriors`: the panel keys with no spatial bounds."""


@dataclass(frozen=True)
class PanelSARPriors(PanelBasePriors):
    """Panel priors with ``rho`` bounds: the base of the SAR and SDM random-effects
    priors and the count panels'."""

    rho_lower: float = -1.0
    rho_upper: float = 1.0


@dataclass(frozen=True)
class _PanelCountBasePriors(PanelSARPriors):
    """The count panels' shared priors: the NB dispersion and the period effects.

    Attributes
    ----------
    alpha_sigma, alpha_nu
        Half-Student-t prior on the NB2 dispersion.
    alpha_fixed
        Hold the dispersion at this value instead (see :class:`NegBinPriors`).
    time_effect_mu, time_effect_sigma
        Normal prior on each period effect; the mean defaults to zero beside
        unit (pair) effects (a shift from the baseline period) and to
        ``log(mean(y))``, or with an offset ``log(mean(y) / mean(exposure))``,
        without them (each period's level).

    The ``sigma2_*`` and ``nu`` fields inherited from the Gaussian panels are
    unused.
    """

    alpha_sigma: float = 2.5
    alpha_nu: float = 3.0
    alpha_fixed: float | None = None
    time_effect_mu: float | None = None
    time_effect_sigma: float = 2.5


@dataclass(frozen=True)
class PanelCountPriors(_PanelCountBasePriors):
    """Priors for the count panels (:class:`neighbayes.models.SARNegBin` & co).

    The dispersion and period-effect priors of :class:`_PanelCountBasePriors`,
    plus the unit effects':

    Attributes
    ----------
    unit_effect_mu
        Mean of the unit effects, a constant: 0, the design carrying the
        level.  A formula without an intercept is refused unless this is set.
    unit_effect_sd_scale
        Scale of the half-Student-t(3) prior on the effects' sd, which is
        learned (the effects are partially pooled).  Default 1.
    """

    unit_effect_mu: float | None = None
    unit_effect_sd_scale: float = 1.0


@dataclass(frozen=True)
class PanelZINBPriors(PanelCountPriors):
    """Priors for the ZINB panels (:class:`neighbayes.models.SARZINB` & co).

    The count part's priors of :class:`PanelCountPriors` (β, ρ, α, the unit
    and period effects), plus the zero part's, named as the count part's with
    a ``_zero`` suffix:

    Attributes
    ----------
    beta_mu_zero, beta_sigma_zero
        Normal prior on the zero part's coefficients; default Gelman et al.
        (2008) on the logit scale, centered at even odds.
    rho_lower_zero, rho_upper_zero
        Uniform bounds on the zero part's ρ; default the count part's.
    """

    beta_mu_zero: float | Any = None
    beta_sigma_zero: float | Any = None
    rho_lower_zero: float | None = None
    rho_upper_zero: float | None = None


@dataclass(frozen=True)
class PanelHurdlePriors(PanelCountPriors):
    """Priors for the hurdle panels (:class:`neighbayes.models.SARHurdleNegBin` & co).

    The count part takes the priors of :class:`PanelCountPriors` (β, ρ, α,
    the unit and period effects); period effects that carry the level are
    centered on the positive counts, ``log mean(y | y > 0)``.  The zero part's
    are named as the count part's with a ``_zero`` suffix:

    Attributes
    ----------
    beta_mu_zero, beta_sigma_zero
        Normal prior on the zero part's coefficients; default Gelman et al.
        (2008) on the logit scale, centered at even odds.
    rho_lower_zero, rho_upper_zero
        Uniform bounds on the zero part's ρ; default the count part's.
    unit_effect_mu_zero, unit_effect_sd_scale_zero
        Mean of the zero part's unit effects (0; its design must carry the
        level unless this is set) and the scale of the half-t(3)
        prior on their learned sd (default 1).
    time_effect_mu_zero, time_effect_sigma_zero
        Normal prior on each of the zero part's period effects: mean zero
        beside unit effects, ``logit(mean(y > 0))`` without them.
    """

    beta_mu_zero: float | Any = None
    beta_sigma_zero: float | Any = None
    rho_lower_zero: float | None = None
    rho_upper_zero: float | None = None
    unit_effect_mu_zero: float | None = None
    unit_effect_sd_scale_zero: float = 1.0
    time_effect_mu_zero: float | None = None
    time_effect_sigma_zero: float = 2.5


@dataclass(frozen=True)
class FlowPanelHurdlePriors(_PanelCountBasePriors):
    """Priors for the hurdle flow panels (:class:`neighbayes.models.SARHurdleNegBinFlow`).

    As :class:`PanelHurdlePriors`, with pair effects in place of unit effects:
    ``pair_effect_mu``, ``pair_effect_sd_scale`` and their ``_zero`` twins.
    """

    pair_effect_mu: float | None = None
    pair_effect_sd_scale: float = 1.0
    beta_mu_zero: float | Any = None
    beta_sigma_zero: float | Any = None
    rho_lower_zero: float | None = None
    rho_upper_zero: float | None = None
    pair_effect_mu_zero: float | None = None
    pair_effect_sd_scale_zero: float = 1.0
    time_effect_mu_zero: float | None = None
    time_effect_sigma_zero: float = 2.5


@dataclass(frozen=True)
class PanelSEMPriors(PanelBasePriors):
    """Panel priors with ``lam`` bounds: the base of the SEM and SDEM
    random-effects priors."""

    lam_lower: float = -1.0
    lam_upper: float = 1.0


@dataclass(frozen=True)
class PanelSDEMPriors(PanelSEMPriors):
    """The base of :class:`PanelSDEMREPriors`."""


# -- Panel random-effects ----------------------------------------------------


@dataclass(frozen=True)
class PanelREMixinPriors:
    r"""Mixin providing the random-effects design's own priors.

    Attributes
    ----------
    unit_effect_sd_nu, unit_effect_sd_scale
        Half-t prior on the random-effect scale,
        :math:`\sigma_\alpha \sim \text{half-}t_\nu(0, A)`.  The default
        ``nu = 1`` is the half-Cauchy of Gelman (2006) and Polson & Scott
        (2012), the weakly informative choice for a hierarchical variance;
        the inverse gamma, conjugate or near-improper, pulls
        :math:`\sigma_\alpha` toward zero and over-shrinks the unit effects
        when units are few or weakly identified.  ``unit_effect_sd_scale``
        (``A``) defaults to ``sd(y)`` at construction, so the prior is
        scale-aware like the Gelman et al. (2008) default for
        :math:`\beta`.  Under ``unit_effects="spatial"`` or ``"double"`` it is
        the scale of the disturbances of the effects' own SAR, whose parameter
        ``unit_effect_lam`` is uniform on the interval of the outcome's.
    time_effect_mu, time_effect_sigma
        Normal prior on each period's effect, a shift from the first period.
        ``time_effect_sigma`` defaults to ``2.5 * sd(y)``.
    """

    unit_effect_sd_nu: float = 1.0
    unit_effect_sd_scale: float | None = None
    time_effect_mu: float = 0.0
    time_effect_sigma: float | None = None


@dataclass(frozen=True)
class PanelOLSREPriors(PanelOLSPriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.OLS` with random unit effects."""


@dataclass(frozen=True)
class PanelSLXREPriors(PanelBasePriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.SLX` with random unit effects."""


@dataclass(frozen=True)
class PanelSARREPriors(PanelSARPriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.SAR` with random unit effects."""


@dataclass(frozen=True)
class PanelSEMREPriors(PanelSEMPriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.SEM` with random unit effects."""


@dataclass(frozen=True)
class PanelSDMREPriors(PanelSARPriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.SDM` with random unit effects."""


@dataclass(frozen=True)
class PanelSDEMREPriors(PanelSDEMPriors, PanelREMixinPriors):
    """Priors for :class:`neighbayes.models.SDEM` with random unit effects."""


# -- Panel Tobit -------------------------------------------------------------


# -- Panel dynamic (adds phi) ------------------------------------------------


@dataclass(frozen=True)
class PanelDynamicBasePriors(PanelBasePriors):
    """Priors shared by every dynamic panel model.

    Adds bounds on the AR(1) coefficient ``phi`` on the lagged dependent
    variable.
    """

    phi_lower: float = -0.95
    phi_upper: float = 0.95


@dataclass(frozen=True)
class PanelOLSDynamicPriors(PanelDynamicBasePriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.OLS`."""


@dataclass(frozen=True)
class PanelSLXDynamicPriors(PanelDynamicBasePriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.SLX`."""


@dataclass(frozen=True)
class PanelSARDynamicPriors(PanelDynamicBasePriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.SAR`."""

    rho_lower: float = -1.0
    rho_upper: float = 1.0


@dataclass(frozen=True)
class PanelSEMDynamicPriors(PanelDynamicBasePriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.SEM`."""

    lam_lower: float = -1.0
    lam_upper: float = 1.0


@dataclass(frozen=True)
class PanelSDMRDynamicPriors(PanelSARDynamicPriors):
    """Priors for the restricted dynamic panel of :class:`neighbayes.models.SDM`."""


@dataclass(frozen=True)
class PanelSDMUDynamicPriors(PanelSARDynamicPriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.SDM`.

    Adds bounds on the time-space cross-term coefficient ``theta``.
    """

    theta_lower: float = -0.95
    theta_upper: float = 0.95


@dataclass(frozen=True)
class PanelSDEMDynamicPriors(PanelSEMDynamicPriors):
    """Priors for the dynamic panel of :class:`neighbayes.models.SDEM`."""


# ---------------------------------------------------------------------------
# Gibbs sampler prior structs
# ---------------------------------------------------------------------------
#
# These carry the **resolved** numeric hyperparameters (β mean/scale as
# scalars or arrays, spatial bounds, α/σ² params) that the numpy / JAX Gibbs
# kernels consume — distinct from the user-facing validation dataclasses
# above.  They live here so every prior container is defined in one place;
# the sampler modules import them from this module.


@dataclass
class GibbsBasePriors:
    """Base priors for all Gibbs samplers.

    Subclasses add model-specific prior fields (e.g. ``sigma2_alpha``,
    ``alpha_sigma``).
    """

    beta_mu: np.ndarray | float = 0.0
    beta_sigma: np.ndarray | float = 1e6
    rho_lower: float = -0.999
    rho_upper: float = 0.999
    beta_cov: np.ndarray | None = None  # full prior covariance; overrides beta_sigma


@dataclass
class GaussianGibbsPriors:
    """Prior hyperparameters for Gaussian spatial Gibbs.

    Parameters
    ----------
    beta_mu : float or ndarray
        Prior mean for β.  Scalar is broadcast to all coefficients.
    beta_sigma : float or ndarray
        Prior standard deviation for β.  Scalar is broadcast.
    sigma2_alpha : float
        Shape hyperparameter of the ``InverseGamma(sigma2_alpha,
        sigma2_beta)`` prior on σ².  Matches the NUTS path exactly so
        that posteriors — and therefore LOO/WAIC — agree between the two
        samplers.  Conjugate with the Gaussian likelihood, so the σ²
        block is an exact closed-form draw (LeSage 2009 convention).
    sigma2_beta : float
        Scale (rate) hyperparameter of the InverseGamma prior on σ².
        Models typically resolve this to ``Var(y)`` at construction so
        the prior mean is scale-aware.
    rho_lower : float
        Lower bound for ρ/λ (from spectral stability).
    rho_upper : float
        Upper bound for ρ/λ (from spectral stability).
    """

    beta_mu: float | np.ndarray = 0.0
    beta_sigma: float | np.ndarray = 1e6
    sigma2_alpha: float = 2.0
    sigma2_beta: float = 1.0
    rho_lower: float = -0.999
    rho_upper: float = 0.999
    beta_cov: np.ndarray | None = None  # full prior covariance; overrides beta_sigma


@dataclass
class NegBinGibbsPriors(GibbsBasePriors):
    """Prior hyperparameters for the latent negative binomial samplers."""

    alpha_sigma: float = 2.5  # Half-Student-t scale for α
    alpha_nu: float = 3.0  # Half-Student-t degrees of freedom for α
    alpha_fixed: float | None = None  # hold α here instead of sampling it


@dataclass
class CountGibbsPriors:
    """Priors of the count models without a latent disturbance: the aspatial
    panels and the flows.

    Parameters
    ----------
    beta_mu, beta_cov : ndarray
        Mean and covariance of the coefficients' Normal prior.
    beta_mu_zero, beta_cov_zero : ndarray, optional
        The same for the zero part of a two-part model.
    alpha_sigma, alpha_nu : float
        Scale and degrees of freedom of α's half-Student-t prior.
    alpha_fixed : float, optional
        Hold α here instead of sampling it.
    rho_bounds, rho_bounds_zero : (float, float)
        Bounds of each part's spatial parameters.
    """

    beta_mu: np.ndarray
    beta_cov: np.ndarray
    beta_mu_zero: np.ndarray | None = None
    beta_cov_zero: np.ndarray | None = None
    alpha_sigma: float = 2.5
    alpha_nu: float = 3.0
    alpha_fixed: float | None = None
    rho_bounds: tuple[float, float] = (-0.999, 0.999)
    rho_bounds_zero: tuple[float, float] = (-0.999, 0.999)

    @property
    def alpha_start(self) -> float:
        """α's starting value."""
        return 1.0 if self.alpha_fixed is None else float(self.alpha_fixed)


@dataclass
class BinaryGibbsPriors(GibbsBasePriors):
    """Prior hyperparameters for the SAR-logit Gibbs sampler.

    All priors are weakly informative by default.  There is no σ²
    parameter (the logit link absorbs the error scale) and no α
    parameter (binary response is always Bernoulli).
    """


@dataclass
class REGibbsPriors(GibbsBasePriors):
    """Prior hyperparameters for the random-effects panels' Gibbs sampler.

    Inherits ``beta_mu`` / ``beta_sigma`` / ``rho_lower`` / ``rho_upper``
    from :class:`GibbsBasePriors`; the interval also bounds the parameter of
    the effects' own SAR.  The models resolve every field to the same values
    their NUTS build uses, so both target one posterior:

    * ``sigma2_alpha``, ``sigma2_beta``: σ² ~ Inv-Γ(sigma2_alpha,
      sigma2_beta), by default 2 and the variance of ``y`` within units.
    * ``unit_effect_sd_nu``, ``unit_effect_sd_scale``: σ_α ~ half-t_ν(0, A),
      half-Cauchy by default (see :class:`PanelREMixinPriors`).
    """

    sigma2_alpha: float = 2.0
    sigma2_beta: float = 1.0
    unit_effect_sd_nu: float = 1.0
    unit_effect_sd_scale: float = 1.0


__all__ = [
    "BasePriors",
    "OLSPriors",
    "SLXPriors",
    "SARPriors",
    "SEMPriors",
    "SDMPriors",
    "SDEMPriors",
    "NegBinPriors",
    "SARNegBinPriors",
    "SEMNegBinPriors",
    "SARTobitPriors",
    "SEMTobitPriors",
    "SDMTobitPriors",
    "SARProbitPriors",
    "SEMProbitPriors",
    "PanelBinaryPriors",
    "PanelSEMBinaryPriors",
    "SARLogitPriors",
    "SEMLogitPriors",
    "MultilevelPriors",
    "PanelBasePriors",
    "PanelOLSPriors",
    "PanelSARPriors",
    "PanelSEMPriors",
    "PanelSDEMPriors",
    "PanelOLSREPriors",
    "PanelSLXREPriors",
    "PanelSARREPriors",
    "PanelSEMREPriors",
    "PanelSDMREPriors",
    "PanelSDEMREPriors",
    "PanelDynamicBasePriors",
    "PanelOLSDynamicPriors",
    "PanelSLXDynamicPriors",
    "PanelSARDynamicPriors",
    "PanelSEMDynamicPriors",
    "PanelSDMRDynamicPriors",
    "PanelSDMUDynamicPriors",
    "PanelSDEMDynamicPriors",
    # Gibbs sampler prior structs
    "GibbsBasePriors",
    "GaussianGibbsPriors",
    "NegBinGibbsPriors",
    "CountGibbsPriors",
    "BinaryGibbsPriors",
    "REGibbsPriors",
    "PriorsLike",
    "resolve_priors",
    "priors_as_dict",
]
