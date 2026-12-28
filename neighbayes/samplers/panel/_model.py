r"""The Gaussian panel with random unit effects, reduced to what a sweep reads.

Every process stacks into one form.  With :math:`D_t` the columns
:math:`(y_t, W y_t, Z_t)`, :math:`c = (1, -\rho, -\beta')'` (no :math:`W y_t` and
no :math:`\rho` without a lag), and :math:`F = I - \lambda W` for spatial errors,
:math:`F = I` otherwise,

.. math::
    F (D_t c - \alpha) = \varepsilon_t \sim N(0, \sigma^2 I), \qquad
    C \alpha \sim N(0, \sigma_\alpha^2 I),

where :math:`C = I` for independent effects and :math:`C = I - \lambda_\alpha W`
for spatial ones.  The effects' conditional is Gaussian with precision
:math:`P = T F'F / \sigma^2 + C'C / \sigma_\alpha^2`, and integrating them out
leaves :math:`|P|^{-1/2} \exp(-c' K c / 2)` with

.. math::
    K = \frac{1}{\sigma^2} \sum_t D_t' F'F D_t
    - \Big(\frac{T}{\sigma^2}\Big)^2 G' P^{-1} G, \qquad G = F'F \bar D .

:math:`\beta` then integrates out of a Gaussian in :math:`c`.  The data enter
through the cross-products and the unit means :math:`\bar D` alone, so nothing
here has a row per unit and period.  Under independent effects without spatial
errors :math:`P` is a multiple of the identity, and nothing is factorized.

The functions take NumPy or JAX arrays; ``xp`` is the library's namespace.  The
parameters of the covariance travel as the vector ``x``, in :attr:`Spec.names`'
order: the spatial parameter, :math:`\log\sigma`, :math:`\lambda_\alpha` and
:math:`\log\sigma_\alpha`, each in the interval ``[lo, hi]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln

from .._utils._beta_prior import priors_precision

#: The fraction of a spatial parameter's interval kept clear at each end, where
#: ``P`` loses its positive definiteness to rounding.
_EDGE = 1e-5


@dataclass(frozen=True)
class Spec:
    """The structure of one model, which the compiled sweep is keyed by."""

    T: int
    N: int
    #: Coefficients: the design's columns.
    k: int
    #: ``"lag"``, ``"error"``, or ``None``.
    process: str | None
    #: Whether the effects follow a SAR of their own.
    spatial: bool
    #: The half-t prior's degrees of freedom on the effects' sd.
    sd_nu: float = 1.0
    #: ``m`` in the ``-m log(1 - rho)`` of period effects inside a lag.
    shift: float = 0.0

    @property
    def names(self) -> tuple[str, ...]:
        """The covariance parameters, in the order of ``x``."""
        return (
            *(("par",) if self.process else ()),
            "log_sigma",
            *(("lam",) if self.spatial else ()),
            "log_sd",
        )

    @property
    def lead(self) -> int:
        """The columns of ``D`` ahead of the design: ``y``, and ``Wy`` with a lag."""
        return 2 if self.process == "lag" else 1

    @property
    def sparse(self) -> bool:
        """Whether ``P`` is a sparse matrix rather than a multiple of the identity."""
        return self.spatial or self.process == "error"


class Values(NamedTuple):
    """``x`` on the scales the formulas use; an absent spatial parameter is 0."""

    par: object
    s2: object
    lam: object
    sd2: object


def values(spec: Spec, x, xp) -> Values:
    at = dict(zip(spec.names, x, strict=True))
    return Values(
        par=at.get("par", 0.0),
        s2=xp.exp(2.0 * at["log_sigma"]),
        lam=at.get("lam", 0.0),
        sd2=xp.exp(2.0 * at["log_sd"]),
    )


def filtered(terms, r):
    """``A0 - r A1 + r² A2`` of a filtered cross-product; ``A0`` alone unfiltered."""
    if len(terms) == 1:
        return terms[0]
    return terms[0] - r * terms[1] + r * r * terms[2]


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def precision_pattern(W: sp.csr_matrix):
    """``(pattern, (I, W + W', W'W))``: the three on the union's CSC structure.

    ``pattern`` is diagonally dominant, hence positive definite, for the
    symbolic analysis.
    """
    N = W.shape[0]
    S, Q = (W + W.T).tocsr(), (W.T @ W).tocsr()
    off = (abs(S) + abs(Q)).tocsr()
    pattern = (sp.diags(1.0 + np.asarray(off.sum(axis=1)).ravel()) + off).tocsc()
    pattern.sort_indices()
    rows, cols = pattern.indices, np.repeat(np.arange(N), np.diff(pattern.indptr))

    def on_pattern(M):
        return np.asarray(M[rows, cols], dtype=np.float64).ravel()

    return pattern, ((rows == cols).astype(np.float64), on_pattern(S), on_pattern(Q))


def panel_data(spec: Spec, y, Z, W, priors) -> tuple[dict, sp.csc_matrix | None]:
    """``(data, pattern)``: the arrays the formulas read, and ``P``'s sparsity.

    ``y`` and ``Z`` are stacked by period, then unit, and ``W`` is one period's.
    ``pattern`` is ``None`` when ``P`` is a multiple of the identity.
    """
    T, N = spec.T, spec.N
    W = sp.csr_matrix(W, dtype=np.float64)

    def lag(M):
        return np.stack([np.asarray(W @ M[t]) for t in range(T)])

    D = np.asarray(y, dtype=np.float64).reshape(T, N, 1)
    if spec.process == "lag":
        D = np.concatenate([D, lag(D)], axis=2)
    D = np.concatenate([D, np.asarray(Z, dtype=np.float64).reshape(T, N, -1)], axis=2)
    rows, means = D.reshape(T * N, -1), D.mean(axis=0)

    pattern, one, on_pattern = None, (1.0,), None
    if spec.sparse:
        pattern, on_pattern = precision_pattern(W)
        one = on_pattern[:1]
    S, G, F = (rows.T @ rows,), (means,), one
    if spec.process == "error":
        lagged = lag(D).reshape(T * N, -1)
        cross = rows.T @ lagged
        Wm = np.asarray(W @ means)
        S += (cross + cross.T, lagged.T @ lagged)
        G += (Wm + np.asarray(W.T @ means), np.asarray(W.T @ Wm))
        F = on_pattern

    mu, P0, P0_mu = priors_precision(priors, spec.k)
    lo, hi = _bounds(spec, priors, float(np.std(y)))
    data = {
        "S": S,
        "G": G,
        "F": F,
        "C": on_pattern if spec.spatial else one,
        "P0": P0,
        "P0_mu": P0_mu,
        "a": float(priors.sigma2_alpha),
        "b": float(priors.sigma2_beta),
        "sd_scale": float(priors.unit_effect_sd_scale),
        "lo": lo,
        "hi": hi,
    }
    return data, pattern


def _bounds(spec: Spec, priors, sd_y: float) -> tuple[np.ndarray, np.ndarray]:
    """The interval of each covariance parameter.

    The spatial parameters keep off their prior's ends by :data:`_EDGE`.  The
    log scales' intervals are far wider than any posterior, and only stop a
    proposal from overflowing.
    """
    width = priors.rho_upper - priors.rho_lower
    spatial = (priors.rho_lower + _EDGE * width, priors.rho_upper - _EDGE * width)
    log_y = np.log(max(sd_y, 1e-300))
    log_scale = np.log(priors.unit_effect_sd_scale)
    interval = {
        "par": spatial,
        "log_sigma": (log_y - 14.0, log_y + 5.0),
        "lam": spatial,
        "log_sd": (log_scale - 10.0, log_scale + 5.0),
    }
    lo, hi = np.array([interval[name] for name in spec.names]).T
    return lo, hi


def start(spec: Spec, y, Z, data: dict) -> np.ndarray:
    """``x`` at the variance components of least squares, without dependence."""
    y = np.asarray(y, dtype=np.float64)
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    r = (y - Z @ beta).reshape(spec.T, spec.N)
    means = r.mean(axis=0)
    at = {
        "par": 0.0,
        "log_sigma": 0.5 * np.log(max(float(np.var(r - means)), 1e-12)),
        "lam": 0.0,
        "log_sd": 0.5 * np.log(max(float(np.var(means)), 1e-12)),
    }
    x = np.array([at[name] for name in spec.names])
    margin = 0.02 * (data["hi"] - data["lo"])
    return np.clip(x, data["lo"] + margin, data["hi"] - margin)


# ---------------------------------------------------------------------------
# The effects and the coefficients integrated out
# ---------------------------------------------------------------------------


def precision(spec: Spec, d: dict, v: Values):
    """``P``: its values on the pattern, or its one diagonal value."""
    return (spec.T / v.s2) * filtered(d["F"], v.par) + filtered(d["C"], v.lam) / v.sd2


class Marginal(NamedTuple):
    """The model at ``x`` with the effects, then the coefficients, integrated out."""

    #: Lower Cholesky factor of the coefficients' precision.
    L: object
    #: ``L⁻¹`` times the prior's and each outcome column's part of the right side.
    H: object
    #: The log density's quadratic part as ``v'Rv``, ``v = (1, 1, -ρ)``.
    R: object
    #: ``log|P|``.
    logdet_P: object


def marginal(spec: Spec, d: dict, v: Values, PinvG, logdet_P, xp, solve_lower):
    """:class:`Marginal`, from ``P⁻¹G`` and ``log|P|``."""
    f, m = spec.T / v.s2, spec.lead
    K = filtered(d["S"], v.par) / v.s2 - f * f * (filtered(d["G"], v.par).T @ PinvG)
    L = xp.linalg.cholesky(K[m:, m:] + d["P0"])
    H = solve_lower(L, xp.concatenate([d["P0_mu"][:, None], K[m:, :m]], axis=1))
    R = 0.5 * (H.T @ H - xp.pad(K[:m, :m], ((1, 0), (1, 0))))
    return Marginal(L, H, R, logdet_P)


def lag_quadratic(R):
    """``(q1, q2)``: ``v'Rv`` is a constant plus ``q1 ρ + q2 ρ²``."""
    return -2.0 * (R[0, 2] + R[1, 2]), R[2, 2]


def log_likelihood(spec: Spec, v: Values, x, fit: Marginal, logdet, xp):
    """``log p(y | x)``, up to :func:`log_constant`."""
    at = dict(zip(spec.names, x, strict=True))
    out = (
        -spec.N * (spec.T * at["log_sigma"] + at["log_sd"])
        - 0.5 * fit.logdet_P
        - xp.log(xp.diagonal(fit.L)).sum()
    )
    if spec.process == "lag":
        q1, q2 = lag_quadratic(fit.R)
        out = out + fit.R[:2, :2].sum() + v.par * (q1 + v.par * q2)
    else:
        out = out + fit.R.sum()
    if spec.process:
        out = out + jacobian(spec, v.par, logdet, xp)
    if spec.spatial:
        out = out + logdet(v.lam)
    return out


def jacobian(spec: Spec, par, logdet, xp):
    """The spatial parameter's ``T log|I - ρW|``, and its period-effects term."""
    out = spec.T * logdet(par)
    return out - spec.shift * xp.log1p(-par) if spec.shift else out


def log_prior(spec: Spec, d: dict, v: Values, x, xp):
    r"""The scales' priors as densities of their logs, up to :func:`log_constant`.

    :math:`\sigma^2` is inverse gamma and :math:`\sigma_\alpha` half-t; the
    spatial parameters are uniform.
    """
    at = dict(zip(spec.names, x, strict=True))
    return (
        -2.0 * d["a"] * at["log_sigma"]
        - d["b"] / v.s2
        + log_prior_sd(spec, d, at["log_sd"], xp)
    )


def log_constant(spec: Spec, d: dict) -> float:
    r"""What :func:`log_likelihood` plus :func:`log_prior` leaves out.

    With it they are the log joint density of ``y``, :math:`\log\sigma^2` and
    :math:`\log\sigma_\alpha` given the spatial parameters.
    """
    a, nu = d["a"], spec.sd_nu
    mean = np.linalg.solve(d["P0"], d["P0_mu"])
    return float(
        -0.5 * spec.N * spec.T * np.log(2.0 * np.pi)
        + 0.5 * np.linalg.slogdet(d["P0"])[1]
        - 0.5 * mean @ d["P0_mu"]
        + a * np.log(d["b"])
        - gammaln(a)
        + np.log(2.0)
        + gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * np.log(nu * np.pi)
        - np.log(d["sd_scale"])
    )


def log_prior_sd(spec: Spec, d: dict, log_sd, xp):
    """The half-t prior on the effects' sd, as a density of its log."""
    nu = spec.sd_nu
    ratio = xp.exp(2.0 * log_sd) / (nu * d["sd_scale"] ** 2)
    return log_sd - 0.5 * (nu + 1.0) * xp.log1p(ratio)


# ---------------------------------------------------------------------------
# Given the effects and the coefficients
# ---------------------------------------------------------------------------


def residual_terms(spec: Spec, d: dict, coef, effects, lagged):
    """``(own, cross, square)``: the residual sum of squares, ``λ`` still free.

    With the effects scaled by ``r`` it is ``own - 2 r cross + r² square``, each a
    tuple of :func:`filtered` terms.  ``coef`` is ``c``, and ``lagged`` is ``W``
    times the effects, which only spatial errors read.
    """
    square = effect_terms(effects, lagged if spec.process == "error" else None)
    return (
        tuple(coef @ S @ coef for S in d["S"]),
        tuple(spec.T * (effects @ (G @ coef)) for G in d["G"]),
        tuple(spec.T * term for term in square),
    )


def effect_terms(effects, lagged=None):
    """The effects' sum of squares, as :func:`filtered` terms given ``W`` times them."""
    own = effects @ effects
    if lagged is None:
        return (own,)
    return own, 2.0 * (effects @ lagged), lagged @ lagged


def residual_ss(terms, par):
    """The residual sum of squares at ``λ``, from :func:`residual_terms`."""
    own, cross, square = (filtered(t, par) for t in terms)
    return own - 2.0 * cross + square


def coefficients(spec: Spec, par, beta, xp):
    """``c = (1, -ρ, -β')'``."""
    head = [1.0, -par] if spec.process == "lag" else [1.0]
    return xp.concatenate([xp.asarray(head), -beta])


# ---------------------------------------------------------------------------
# The proposal of the covariance parameters
# ---------------------------------------------------------------------------

#: Degrees of freedom of the independence proposal.
PROPOSAL_NU = 5.0
#: Warmup sweeps on the random walk before the independence proposal takes over.
WALK_SWEEPS = 50


def to_free(x, d, xp):
    """``x`` on the real line, each coordinate by the logit of its interval."""
    return xp.log((x - d["lo"]) / (d["hi"] - x))


def from_free(u, d, xp):
    """``(x, log|dx/du|)``, up to a constant."""
    p = 1.0 / (1.0 + xp.exp(-u))
    return (
        d["lo"] + (d["hi"] - d["lo"]) * p,
        -(xp.logaddexp(0.0, u) + xp.logaddexp(0.0, -u)).sum(),
    )


def proposal_log_density(z, xp):
    """The independence proposal at standardized ``z``, up to a constant."""
    q = z.shape[0]
    return -0.5 * (PROPOSAL_NU + q) * xp.log1p(z @ z / PROPOSAL_NU)


def adapt_proposal(mean, cov, count, u):
    """The running mean and covariance of ``u``, recent sweeps weighing more.

    The step ``2 / (count + 2)`` weighs sweep ``i`` in proportion to ``i``, so the
    walk from the starting point fades out of the moments.
    """
    step = 2.0 / (count + 2.0)
    dev = u - mean
    cov = (1.0 - step) * (cov + step * (dev[:, None] * dev[None, :]))
    return mean + step * dev, cov, count + 1.0
