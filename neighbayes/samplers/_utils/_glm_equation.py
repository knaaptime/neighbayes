r"""One count or logit equation with a materialized filtered design.

.. math::

    \eta = (I_T \otimes A(\rho))^{-1} X\theta_x + D_g c + D_\tau\tau,
    \qquad c \sim N(\mu, \sigma^2 I),

stacked time-first over ``T`` periods of ``N`` groups (spatial units, or
origin–destination pairs), with ``θ = (θ_x, τ)``.  The filter is
:class:`NoFilter` for an aspatial equation, the only kind that takes the group
effects ``c``, or one of :mod:`neighbayes.samplers.flow._filters`.
:meth:`MaterializedEquation.update` takes one sweep's Gaussian working data
``(z, ω)`` on a subset of the rows — Pólya–Gamma for a logit or an NB count —
and draws each filter parameter with ``θ`` and the group effects integrated
out, then ``(θ, c)`` jointly; ``η`` is then recomputed on every row.  Rows
outside the subset do not enter the likelihood (a ZINB count on its active rows,
a hurdle count on its positive rows); a group with no working rows draws its
effect from the prior.

A count sampler's chain moves one equation, or two for the two-part models, through
``eta``, ``update``, ``exact_sd_move``, ``level_direction`` and ``draw``.  The
separable flows' :class:`~neighbayes.samplers.flow._equation.StructuredEquation`
has the same five, so each chain serves both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._beta_prior import beta_prior_precision
from ._group_effects import (
    GroupEffects,
    GroupProjector,
    collapsed_log_density,
    draw_collapsed,
)
from ._slice import SliceWidthState, slice_sample_1d_adaptive, update_slice_width


class NoFilter:
    """``A = I``: the aspatial model."""

    names: tuple[str, ...] = ()

    def solve(self, rho: dict, X: np.ndarray) -> np.ndarray:
        return X

    def init(self, rng: np.random.Generator) -> dict:
        return {}

    def named(self, rho: dict) -> dict:
        return {}


@dataclass
class CountPanelFE:
    """Effects of the rows of a time-first stacked design.

    ``groups`` holds the random effects, one per unit or pair, and ``D_tau`` the
    ``(N·T, n_tau)`` period dummies.
    """

    groups: Optional[GroupEffects] = None
    D_tau: Optional[np.ndarray] = None

    @property
    def n_tau(self) -> int:
        return 0 if self.D_tau is None else self.D_tau.shape[1]


def const_col(X) -> tuple[Optional[int], float]:
    """``(index, value)`` of a design's constant column, ``(None, 1.0)`` without one."""
    const = np.flatnonzero(np.all(X == X[:1], axis=0) & (X[0] != 0))
    return (int(const[0]), float(X[0, const[0]])) if const.size else (None, 1.0)


def init_least_squares(target, X, fe, rows, rng, jitter: float = 0.1):
    """``(θ, c)`` at least squares on ``target`` over ``rows``, ``θ`` jittered, the
    group effects from the residual."""
    D = X if fe.D_tau is None else np.hstack([X, fe.D_tau])
    theta = (
        np.linalg.lstsq(D[rows], target[rows], rcond=None)[0]
        if D.shape[1]
        else np.zeros(0)
    )
    theta = theta + rng.normal(0.0, jitter, size=theta.size)
    if fe.groups is None:
        return theta, None
    group, n = fe.groups.row_group[rows], fe.groups.n_groups
    resid = (target - D @ theta)[rows]
    count = np.maximum(np.bincount(group, minlength=n), 1)
    return theta, np.bincount(group, weights=resid, minlength=n) / count


def init_from_counts(y, X, fe, rows, rng, offset=None):
    """:func:`init_least_squares` on ``log(y + ½) − offset``."""
    target = np.log(np.asarray(y, dtype=np.float64) + 0.5)
    if offset is not None:
        target = target - offset
    return init_least_squares(target, X, fe, rows, rng)


class MaterializedEquation:
    """One equation ``η = (I_T ⊗ A)⁻¹Xθ_x + D_g c + D_τ τ`` with ``U`` materialized.

    Parameters
    ----------
    X : ndarray, shape (N·T, k)
        Time-first stacked design (absorbed columns already dropped).
    filt
        :class:`NoFilter`, or a filter from :mod:`neighbayes.samplers.flow._filters`.
    mu0 : ndarray, shape (k + n_tau,)
    prec0 : ndarray, shape (k + n_tau,) or (k + n_tau, k + n_tau)
        Normal prior on ``θ = (θ_x, τ)``: its precision, or the diagonal of it.
    fe : CountPanelFE or None
        Group effects and period dummies; ``None`` for neither.
    theta, c : ndarray
        Starting ``θ`` and group effects.
    params : dict, optional
        Starting filter parameters (``filt.init`` draws some); none for ``NoFilter``.
    """

    def __init__(
        self,
        X: np.ndarray,
        filt,
        mu0,
        prec0,
        fe=None,
        *,
        theta,
        c: Optional[np.ndarray] = None,
        params: Optional[dict] = None,
    ):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        self.filt = filt
        self.fe = CountPanelFE() if fe is None else fe
        self.mu0 = np.asarray(mu0, dtype=np.float64)
        self.prec0 = np.asarray(prec0, dtype=np.float64)
        P0 = self.prec0
        self._P0 = np.diag(P0) if P0.ndim == 1 else P0
        if self.mu0.size != self.X.shape[1] + self.fe.n_tau:
            raise ValueError("priors must cover the design columns and periods")
        self.params = {} if params is None else dict(params)
        self.theta = np.asarray(theta, dtype=np.float64).copy()
        self.c = None if c is None else np.asarray(c, dtype=np.float64).copy()
        self.widths = {name: SliceWidthState() for name in filt.names}
        groups = self.fe.groups
        self._g_idx = groups.row_group if groups is not None else None
        self.U = self._with_periods(filt.solve(self.params, self.X))
        self.eta = self._eta_of(self.U)

    @property
    def k(self) -> int:
        return self.X.shape[1]

    def _with_periods(self, U: np.ndarray) -> np.ndarray:
        """``[U, D_τ]``, the design of ``θ``."""
        return U if self.fe.D_tau is None else np.hstack([U, self.fe.D_tau])

    def _eta_of(self, U: np.ndarray) -> np.ndarray:
        e = U @ self.theta
        return e if self.c is None else e + self.c[self._g_idx]

    def _projector(self, rows, omega):
        groups = self.fe.groups
        if groups is None:
            return None
        g = groups.row_group if rows is None else groups.row_group[rows]
        spec = GroupEffects(g, groups.n_groups, groups.mu, groups.sigma)
        return GroupProjector(spec, omega)

    def exact_sd_move(self, loglik, rng) -> None:
        """Non-centered sd step on the exact likelihood (see
        :func:`~._group_effects.exact_noncentered_sd`).

        ``loglik(eta)`` gives the data log-likelihood at a full predictor
        ``eta``; the group part is rescaled ``μ + σ c̃`` with ``c̃`` held.
        No-op unless the group sd is learned.
        """
        from dataclasses import replace

        from ._group_effects import exact_noncentered_sd

        groups = self.fe.groups
        if groups is None or groups.sigma_scale is None or self.c is None:
            return
        g = groups.row_group
        mean = groups.mu
        ct = (self.c - mean) / groups.sigma
        a = ct[g]
        rest = self.eta - (self.c - mean)[g]
        sd = exact_noncentered_sd(
            groups.sigma, groups.sigma_scale, lambda s: loglik(rest + s * a), rng
        )
        self.fe = replace(self.fe, groups=replace(groups, sigma=sd))
        self.c = mean + sd * ct
        self.eta = rest + sd * a

    def level_direction(self):
        """``(v, log_prior, apply)`` for a shift ``η → η + t·v`` of the level.

        The level is carried by the intercept column when there is one (``v``
        its filtered column), else by period effects covering every row, else
        by the group effects (all shifted by ``t``).  The intercept comes first:
        shifting pooled group effects would move their mean off the prior's,
        which is exactly what their sd is estimated from.  ``log_prior(t)`` is
        the carrier's log prior at the shift; ``apply(t)`` makes it.  ``None``
        when nothing carries a level.
        """
        k = self.k
        j, _ = const_col(self.X)
        if j is not None:

            def log_prior(t):
                d = self.theta - self.mu0
                d[j] += t
                return -0.5 * float(d @ self._P0 @ d)

            def shift(t):
                self.theta = self.theta.copy()
                self.theta[j] += t

            v = self.U[:, j].copy()
        elif self.fe.D_tau is not None and np.all(self.fe.D_tau.sum(axis=1) == 1.0):

            def log_prior(t):
                d = self.theta - self.mu0
                d[k:] += t
                return -0.5 * float(d @ self._P0 @ d)

            def shift(t):
                self.theta = self.theta.copy()
                self.theta[k:] += t

            v = np.ones(self.eta.size)
        elif self.c is not None:
            groups = self.fe.groups
            v = np.ones(self.eta.size)

            def log_prior(t):
                dev = self.c + t - groups.mu
                return -0.5 * float(np.sum(dev**2)) / groups.sigma**2

            def shift(t):
                self.c = self.c + t
        else:
            return None

        def apply(t):
            shift(t)
            self.eta = self.eta + t * v

        return v, log_prior, apply

    def _slice_param(self, name, density, rng, tuning) -> None:
        """Slice one filter parameter; ``density`` takes the filtered design."""
        filt, params = self.filt, self.params
        U_at = filt.path(params, name, self.X)  # at the others' current values

        def log_density(v):
            try:
                return density(U_at(v))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                return -np.inf

        lower, upper = filt.bounds(params, name)
        new, _, left, right = slice_sample_1d_adaptive(
            log_density,
            params[name],
            lower=lower,
            upper=upper,
            width_state=self.widths[name],
            rng=rng,
        )
        if tuning:
            update_slice_width(self.widths[name], left, right)
        params[name] = float(new)

    def update(
        self,
        rows: Optional[np.ndarray],
        z: np.ndarray,
        omega: np.ndarray,
        rng: np.random.Generator,
        tuning: bool,
    ) -> None:
        """Draw the filter parameters, then ``(θ, c)``, from working data on ``rows``.

        ``rows`` is a boolean mask or index array (``None`` for every row);
        ``z`` and ``omega`` are given on those rows only.
        """
        take = (lambda U: U) if rows is None else (lambda U: U[rows])
        proj = self._projector(rows, omega)

        def density(U):
            U = take(self._with_periods(U))
            return collapsed_log_density(U, z, omega, self.mu0, self.prec0, proj)

        for name in self.filt.names:
            self._slice_param(name, density, rng, tuning)
        U = self._with_periods(self.filt.solve(self.params, self.X))
        theta, c_new = draw_collapsed(
            take(U), z, omega, self.mu0, self.prec0, proj, rng
        )
        self.theta = theta
        if c_new is not None:
            self.c = c_new
            groups = self.fe.groups
            if groups.sigma_scale is not None:
                from dataclasses import replace

                from ._group_effects import interweave_group_sd

                g = groups.row_group if rows is None else groups.row_group[rows]
                new_groups, self.c = interweave_group_sd(
                    groups,
                    self.c,
                    z - take(U) @ theta,
                    omega,
                    g,
                    rng,
                )
                self.fe = replace(self.fe, groups=new_groups)
        self.U = U
        self.eta = self._eta_of(U)

    def draw(self) -> dict:
        """The current parameters: each ρ, ``beta``, and whatever effects there are.

        ``time_effect``, ``group_effect`` and, when it is learned,
        ``group_effect_sd``.
        """
        out = self.filt.named(self.params) | {"beta": self.theta[: self.k]}
        if self.fe.n_tau:
            out["time_effect"] = self.theta[self.k :]
        if self.c is not None:
            out["group_effect"] = self.c
            if self.fe.groups.sigma_scale is not None:
                out["group_effect_sd"] = self.fe.groups.sigma
        return out


def panel_equation(X, filt, mu, cov, fe, *, theta, c, rho=None) -> MaterializedEquation:
    """The equation of design ``X`` under the prior ``N(mu, cov)`` on ``θ``."""
    mu, precision, _ = beta_prior_precision(mu, None, cov, X.shape[1] + fe.n_tau)
    return MaterializedEquation(
        X, filt, mu, precision, fe, theta=theta, c=c, params=rho
    )


def count_equation(y, X, filt, fe, priors, rng, offset=None) -> MaterializedEquation:
    """The log-mean equation of ``y``, started at least squares on ``log(y + ½)``.

    ``priors.beta_*`` cover the coefficients and then the period effects.
    """
    rho = filt.init(rng)
    every = np.ones(len(y), bool)
    theta, c = init_from_counts(y, X, fe, every, rng, offset=offset)
    return panel_equation(
        X, filt, priors.beta_mu, priors.beta_cov, fe, theta=theta, c=c, rho=rho
    )


def like_eta(values, eta) -> np.ndarray:
    """``values``, stacked like the counts, in the shape of ``eta``; zeros for ``None``."""
    if values is None:
        return np.zeros(eta.shape)
    return np.asarray(values, dtype=np.float64).reshape(eta.shape)
