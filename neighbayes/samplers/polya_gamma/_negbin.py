r"""Pólya–Gamma Gibbs for the negative binomial.

Given weights :math:`\omega_i \sim \mathrm{PG}(y_i + \alpha, \eta_i - \log\alpha)`
(:func:`_sample_omega`) an NB2 count is Gaussian in its log mean, with
precision :math:`\omega_i` and working response :math:`(y_i - \alpha)/(2\omega_i) +
\log\alpha`.  The dispersion is drawn by a slice on :math:`\log\alpha`
(:func:`_sample_alpha`), and :func:`pg_information_ratio` measures how much the
augmentation slows the chain.

References
----------
Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference
for logistic models using Pólya–Gamma latent variables.
*Journal of the American Statistical Association*, 108(504), 1339–1349.

Neal, R. M. (2003). Slice sampling. *Annals of Statistics*, 31(3), 705–767.
"""

from __future__ import annotations

import warnings

import numpy as np

from ...models.priors import CountGibbsPriors, NegBinGibbsPriors
from .._utils._count_loglik import nb_eta_loglik
from .._utils._glm_equation import like_eta
from .._utils._polyagamma import sample_polyagamma
from .._utils._slice import slice_sample_1d

#: Ratio of the Pólya–Gamma working precision to the negative binomial's
#: Fisher information above which :func:`warn_pg_information` warns.
PG_INFORMATION_RATIO_WARN = 10.0


def pg_information_ratio(y, eta, alpha: float) -> float:
    r"""``Σ E[ω | y, η] / Σ I(η)``: the PG working precision over the NB's information.

    Given ``ω ~ PG(y + α, ψ)``, ``ψ = η − log α``, the working model's
    precision for ``η_i`` is ``E ω_i = (y_i + α) tanh(ψ_i/2) / (2ψ_i)``; the
    negative binomial's Fisher information is ``μ_i α / (μ_i + α)``.  Near one
    when ``α`` is near the counts' scale, the ratio grows as ``α`` leaves it
    in either direction, and with it the information the augmentation adds
    and the sweeps it takes to mix.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    eta = np.asarray(eta, dtype=np.float64).ravel()
    psi = np.clip(eta - np.log(alpha), -20.0, 20.0)
    small = np.abs(psi) < 1e-6
    tilt = np.where(small, 0.25, np.tanh(0.5 * psi) / (2.0 * np.where(small, 1.0, psi)))
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    return float(np.sum((y + alpha) * tilt) / np.sum(mu * alpha / (mu + alpha)))


def warn_pg_information(ratios, alpha: float, mean_count: float) -> None:
    """Warn when the chains' largest :func:`pg_information_ratio` is high."""
    ratio = float(np.max(ratios))
    if ratio <= PG_INFORMATION_RATIO_WARN:
        return
    warnings.warn(
        f"The Pólya–Gamma augmentation carries {ratio:.0f} times the negative "
        f"binomial's information about the log-means (at the last draw, "
        f"alpha = {alpha:.3g} against a mean count of {mean_count:.3g}), so the "
        "sampler will mix slowly.  The augmentation is tightest when alpha is "
        "near the counts' scale: with alpha far above the mean (counts close "
        "to Poisson) hold it with priors={'alpha_fixed': ...} at 10 to 20 times "
        "the mean.",
        UserWarning,
        stacklevel=3,
    )


def _sample_omega(
    y: np.ndarray,
    alpha: float,
    psi: np.ndarray,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw :math:`\\omega \\sim \\mathrm{PG}(y + \\alpha, \\psi)`.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Integer responses.
    alpha : float
        NB dispersion parameter.
    psi : ndarray, shape (n,)
        Current tilting :math:`\\psi = \\eta - \\log\\alpha`.

    Notes
    -----
    The shape parameter ``h = y + alpha`` is clamped to ``1e-3`` to avoid
    the ``polyagamma`` ``"alternate"`` method's rejection of values
    below :math:`\\sim 10^{-3}`.  The hybrid sampler (``method=None``)
    automatically selects the saddle approximation for large ``h``,
    which is O(1) per draw regardless of ``h`` magnitude.
    """
    h = np.maximum(y + alpha, 1e-3)
    # Clamp psi to prevent the PG rejection sampler from
    # hanging on extreme |z| values.  For |z| > 20 the tilting is
    # saturated (tanh(z/2) ≈ 1), so clipping has negligible effect.
    psi_clamped = np.clip(psi, -20.0, 20.0)
    return sample_polyagamma(h, psi_clamped, rng=rng)


def _sample_alpha(
    alpha: float,
    y: np.ndarray,
    eta: np.ndarray,
    priors: NegBinGibbsPriors,
    *,
    rng: np.random.Generator,
    cell_mask: np.ndarray | None = None,
    y_tab: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """Draw α | y, η by a slice on log(α), from its current value ``alpha``.

    Log-density on the log(α) scale:
        log p(log α | y, η) = log α + Σ_i log NB(y_i | exp(η_i), α) + log p(α)

    where log α is the Jacobian from the change of variables α = exp(log α),
    and p(α) is the Half-Student-t(ν_α, σ_α) prior — the same prior the
    PyMC/NUTS builders place via ``pm.HalfStudentT`` and the same kernel the
    JAX samplers use, so a model's posterior does not depend on
    ``backend``.

    Parameters
    ----------
    alpha : float
    y : ndarray of shape (n,)
        Counts.
    eta : ndarray of shape (n,)
        Log means.
    priors : NegBinGibbsPriors
        Prior hyperparameters (alpha_sigma, alpha_nu).
    rng : numpy.random.Generator
        Random state.
    cell_mask : ndarray of bool, shape (n,), optional
        Live cells; masked cells drop out of every term (the tabulated
        ``Σ gammaln(y+α)`` runs over live counts only).
    y_tab : (y_vals, y_counts), optional
        Pre-tabulated ``np.unique(y_live, return_counts=True)`` of the live
        cells, to hoist the per-call sort out of a Gibbs loop; must align
        with ``y`` after ``cell_mask`` is applied.

    Returns
    -------
    alpha_new : float
        New draw of α, or ``priors.alpha_fixed`` when the priors hold α fixed.
    """
    fixed = getattr(priors, "alpha_fixed", None)
    if fixed is not None:
        return float(fixed)
    alpha_sigma = priors.alpha_sigma
    alpha_nu = priors.alpha_nu
    log_alpha = np.log(alpha)

    # α-independent pieces of Σ log NB(y | μ, α), computed once per draw:
    #   Σ log NB = Σ gammaln(y+α) − N·gammaln(α) + Σ y·η − Σ (y+α)·log(μ+α)
    #              + N·α·log α       (dropping −Σ log y!, constant in α)
    # Σ gammaln(y+α) runs over the distinct counts only, and log μ = η exactly,
    # so each evaluation is one log over the data instead of two gammaln and
    # three logs (the dominant cost of the α block on large flow data).
    from scipy.special import gammaln

    y_arr = np.asarray(y, dtype=np.float64)
    if cell_mask is not None:
        y_arr = y_arr[cell_mask]
        eta = eta[cell_mask]
    if y_tab is None:
        y_vals, y_counts = np.unique(y_arr, return_counts=True)
    else:
        y_vals, y_counts = y_tab
    n_obs = y_arr.size
    y_dot_eta = float(y_arr @ eta)
    mu = np.exp(eta)

    def log_density(log_a: float) -> float:
        """Log-density on the log(α) scale."""
        alpha = np.exp(log_a)
        if alpha <= 0:
            return -np.inf

        log_mu_a = np.log(mu + alpha)
        total_log_lik = (
            float(y_counts @ gammaln(y_vals + alpha))
            - n_obs * gammaln(alpha)
            + y_dot_eta
            - float(y_arr @ log_mu_a)
            - alpha * float(log_mu_a.sum())
            + n_obs * alpha * log_a
        )

        # Half-Student-t(nu, sigma) prior on alpha:
        #   p(alpha) ∝ (1 + alpha^2 / (nu * sigma^2))^{-(nu+1)/2}
        # Matches the PyMC/NUTS path (pm.HalfStudentT) and the JAX
        # samplers.  A HalfNormal here would be a hard wall at alpha ≈ 4*sigma,
        # which prevents the NB from representing near-equidispersed
        # (Poisson-like) data at all.
        log_prior = (
            -0.5
            * (alpha_nu + 1.0)
            * np.log1p((alpha * alpha) / (alpha_nu * alpha_sigma * alpha_sigma))
        )

        # Jacobian: d(alpha)/d(log_alpha) = alpha, so log|J| = log(alpha) = log_a
        return log_a + total_log_lik + log_prior

    # Slice sample on log(alpha) with bounds
    log_alpha_new, _ = slice_sample_1d(
        log_density=log_density,
        x0=log_alpha,
        lower=-10.0,  # alpha > exp(-10) ≈ 4.5e-5
        upper=10.0,  # alpha < exp(10) ≈ 22026
        w=0.5,
        rng=rng,
    )

    return np.exp(log_alpha_new)


def _nb_loglik_pointwise(
    y: np.ndarray,
    eta: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute pointwise NB log-likelihood.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Integer response.
    eta : ndarray of shape (n,)
        Latent log-mean.
    alpha : float
        NB dispersion parameter.

    Returns
    -------
    log_lik : ndarray of shape (n,)
        Pointwise log-likelihood values.

    Notes
    -----
    This is the **full NB2 log-pmf**, including the ``-log Γ(y+1)``
    normalizing term.  That term is draw-independent, so it does not
    affect the α slice sampler (whose internal densities deliberately
    omit it), but it is essential here: without it every stored NB
    log-likelihood is shifted by ``+log(y!)``, which corrupts pointwise
    LOO/WAIC and makes NB elpd incomparable with the Poisson site (which
    stores the full pmf).
    """
    from scipy.special import gammaln

    mu = np.exp(eta)
    return (
        gammaln(y + alpha)
        - gammaln(alpha)
        - gammaln(y + 1.0)
        + y * np.log(mu / (mu + alpha))
        + alpha * np.log(alpha / (mu + alpha))
    )


class PGNegBinChain:
    r"""One chain of the NB2 sampler for an equation ``eq`` of the log mean.

    ``offset`` adds to the log mean outside the filter.  One sweep, partially
    collapsed:

    1. ``ω ~ PG(y + α, η − log α)``, leaving a Gaussian working model.
    2. The equation (:class:`~.._utils._glm_equation.MaterializedEquation`): each
       ρ by a slice with ``θ`` integrated out; ``(θ, c)`` jointly, ``θ`` with
       ``c`` integrated out through the ω-weighted within transform of
       :mod:`~.._utils._group_effects`; then the effects' sd, centered and
       non-centered (interweaving, so σ mixes at small T), the latter again on
       the exact NB likelihood.
    3. ``α`` by a slice on ``log α``, unless ``alpha_fixed`` holds it.

    The filtered design is materialized, which suits the aspatial panels and
    unrestricted flows of moderate ``n``; the separable flow has a sampler of
    its own (:mod:`~..flow._negbin_separable`).
    """

    def __init__(self, y, eq, priors: CountGibbsPriors, rng, offset=None):
        self.y, self.eq = like_eta(y, eq.eta), eq
        self.offset = like_eta(offset, eq.eta)
        self.priors, self.rng = priors, rng
        self.alpha = priors.alpha_start

    @property
    def log_mean(self) -> np.ndarray:
        return self.eq.eta + self.offset

    def sweep(self, tuning: bool) -> None:
        y, off, alpha, rng = self.y, self.offset, self.alpha, self.rng
        # The Pólya–Gamma tilt is on the log mean; the equation's working
        # response is the log mean's less the offset.
        omega = _sample_omega(y, alpha, self.log_mean - np.log(alpha), rng=rng)
        z = 0.5 * (y - alpha) / omega + np.log(alpha) - off
        self.eq.update(None, z, omega, rng, tuning)
        self.eq.exact_sd_move(lambda eta: nb_eta_loglik(y, eta + off, alpha), rng)
        self.alpha = _sample_alpha(alpha, y, self.log_mean, self.priors, rng=rng)

    def draw(self, pointwise: bool) -> dict:
        """The equation's parameters and ``alpha``; ``pointwise`` adds ``log_lik``."""
        out = self.eq.draw() | {"alpha": self.alpha}
        if pointwise:
            out["log_lik"] = _nb_loglik_pointwise(self.y, self.log_mean, self.alpha)
        return out

    def information_ratio(self) -> float:
        """:func:`~..polya_gamma._negbin.pg_information_ratio` at the current state."""
        return pg_information_ratio(self.y, self.log_mean, self.alpha)
