r"""Posterior summaries of the hurdle NB models.

A hurdle's zero part gives :math:`\pi = P(y > 0)` and its count part a
zero-truncated NB2, so

.. math::

    E[y \mid y > 0] = \frac{\mu}{1 - p_0}, \qquad
    E[y] = \pi \, \frac{\mu}{1 - p_0}, \qquad
    p_0 = \Big(\frac{\alpha}{\mu + \alpha}\Big)^{\alpha}.

The impacts and probabilities are those of
:class:`~neighbayes.models._mixins._two_part.TwoPartMixin`; the zero part is
``equation="zero"`` there.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from ._two_part import _SUMMARY_DRAWS, TwoPartMixin, _expit, _nb_zero_prob


def _truncated_mean(eta_cnt: np.ndarray, alpha: float) -> np.ndarray:
    mu = np.exp(np.clip(eta_cnt, -30.0, 30.0))
    p0 = _nb_zero_prob(eta_cnt, alpha)
    # μ / (1 − p₀) → 1 as μ → 0 (the truncated NB concentrates on y = 1).
    return np.where(p0 < 1.0, mu / np.maximum(1.0 - p0, 1e-300), 1.0)


def _draw_truncated_nb(rng, mu: np.ndarray, alpha: float) -> np.ndarray:
    """Zero-truncated NB2 draws by resampling the zeros."""
    p = alpha / (alpha + mu)
    y = rng.negative_binomial(alpha, p)
    zero = y == 0
    for _ in range(1000):
        if not zero.any():
            break
        y[zero] = rng.negative_binomial(alpha, p[zero])
        zero = y == 0
    # Left only where p₀ ≈ 1, where the truncated NB is essentially y = 1.
    y[zero] = 1
    return y


class HurdleMixin(TwoPartMixin):
    """Priors, fitted means and prediction for the hurdle models.

    Hosts provide ``_y`` (the counts), ``priors`` and the two designs.
    """

    # ------------------------------------------------------------------
    # Priors (shared by the Gibbs and NUTS paths)
    # ------------------------------------------------------------------

    @property
    def _positive_mean(self) -> float:
        y = np.asarray(self._y, dtype=np.float64)
        pos = y[y > 0]
        return float(pos.mean()) if pos.size else 1.0

    @property
    def _positive_share(self) -> float:
        return float(np.mean(np.asarray(self._y) > 0))

    def _hurdle_beta_prior(self, X, names) -> tuple[np.ndarray, np.ndarray]:
        """Count part: the Normal form of Gelman et al. (2008) on the log scale."""
        from .._base._shared import gelman_default_beta_prior

        k = X.shape[1]
        mu, sd = gelman_default_beta_prior(
            np.full(X.shape[0], self._positive_mean), X, list(names), link="log"
        )
        mu = np.broadcast_to(np.asarray(self.priors.get("beta_mu", mu), float), (k,))
        sd = np.broadcast_to(np.asarray(self.priors.get("beta_sigma", sd), float), (k,))
        return mu.copy(), sd.copy()

    def _hurdle_gamma_prior(self, Z, names) -> tuple[np.ndarray, np.ndarray]:
        """Zero part: the Normal form of Gelman et al. (2008) on the logit scale."""
        from .._base._shared import gelman_default_beta_prior

        p = Z.shape[1]
        d = (np.asarray(self._y) > 0).astype(np.float64)
        mu, sd = gelman_default_beta_prior(d, Z, list(names), link="logit")
        mu = np.broadcast_to(
            np.asarray(self.priors.get("beta_mu_zero", mu), float), (p,)
        )
        sd = np.broadcast_to(
            np.asarray(self.priors.get("beta_sigma_zero", sd), float), (p,)
        )
        return mu.copy(), sd.copy()

    def _hurdle_cov(self, y, X, names, link, mu_key, sigma_key):
        """``(mu, cov)``: Gelman et al.'s full prior on one part, or the user's
        diagonal ``sigma_key`` prior; a user's ``mu_key`` replaces the mean."""
        from .._base._shared import gelman_default_beta_cov

        k = X.shape[1]
        mu, cov = gelman_default_beta_cov(y, X, list(names), link=link)
        mu = np.broadcast_to(
            np.asarray(self.priors.get(mu_key, mu), float), (k,)
        ).copy()
        if self.priors.get(sigma_key) is not None:
            sd = np.broadcast_to(np.asarray(self.priors[sigma_key], float), (k,))
            cov = np.diag(sd**2)
        return mu, cov

    def _hurdle_beta_cov(self, X, names) -> tuple[np.ndarray, np.ndarray]:
        """Count part's ``(mu, cov)``, the full form of :meth:`_hurdle_beta_prior`."""
        y = np.full(X.shape[0], self._positive_mean)
        return self._hurdle_cov(y, X, names, "log", "beta_mu", "beta_sigma")

    def _hurdle_gamma_cov(self, Z, names) -> tuple[np.ndarray, np.ndarray]:
        """Zero part's ``(mu, cov)``, the full form of :meth:`_hurdle_gamma_prior`."""
        d = (np.asarray(self._y) > 0).astype(np.float64)
        return self._hurdle_cov(d, Z, names, "logit", "beta_mu_zero", "beta_sigma_zero")

    def _hurdle_alpha(self) -> tuple[float, float, Optional[float]]:
        """``(alpha_sigma, alpha_nu, alpha_fixed)`` of the truncated count."""
        from .._base._nb import nb_alpha_fixed

        return (
            float(self.priors.get("alpha_sigma", 2.5)),
            float(self.priors.get("alpha_nu", 3.0)),
            nb_alpha_fixed(self.priors),
        )

    # ------------------------------------------------------------------
    # Effects in both halves (panel hosts with CountPanelFEMixin)
    # ------------------------------------------------------------------

    def _binary_effects_design(self, n_groups: int, T: int) -> None:
        """The binary design under the effects (and Mundlak means); warns on
        groups that never switch between zero and positive counts.

        Keeps ``_sel_keep`` (raw columns kept, ``None`` when all are),
        ``_sel_design_feature_names`` and ``_sel_mundlak_names``.
        """
        from ._count_panel import effects_design

        names = list(self._sel_feature_names)
        self._sel_design_feature_names = list(names)
        Z_new, names_new, keep, mundlak_names, slopes = effects_design(
            self._Z, names, n_groups, T, self._count_effects, self._mundlak
        )
        self._Z, self._sel_feature_names = Z_new, names_new
        self._sel_keep, self._sel_mundlak_names = keep, mundlak_names
        if slopes:
            warnings.warn(
                f"{slopes} vary only over time and are absorbed by the period "
                "effects in the zero part; their coefficients are not "
                "identified.",
                UserWarning,
                stacklevel=4,
            )
        if self._fe_groups:
            share = np.bincount(
                self._row_group,
                weights=(np.asarray(self._y) > 0).astype(float),
                minlength=n_groups,
            ) / float(T)
            n_fixed = int(np.sum((share == 0.0) | (share == 1.0)))
            if n_fixed:
                warnings.warn(
                    f"{n_fixed} of {n_groups} {self._effect_index}s never switch between zero and "
                    "positive counts; their zero-part effects are informed only by "
                    "the pooled effect distribution.",
                    UserWarning,
                    stacklevel=4,
                )

    def _count_fe_priors(self) -> dict:
        """Count-part effects, centred on the positive counts (``log mean(y | y > 0)``)."""
        level = float(np.log(max(self._positive_mean, 1e-3)))
        return self._effect_priors(level, self._X)

    def _sel_fe_priors(self) -> dict:
        """Zero-part effects, centred at ``logit(mean(y > 0))``; keys ``*_zero``."""
        share = float(np.clip(self._positive_share, 1e-3, 1.0 - 1e-3))
        return self._effect_priors(
            float(np.log(share / (1.0 - share))), self._Z, zero=True
        )

    def _sel_fe_spec(self):
        """The zero part's :class:`~neighbayes.samplers.count_panel.CountPanelFE`."""
        from ...samplers.count_panel import CountPanelFE

        groups = None
        if self._fe_groups:
            groups = self._group_spec(
                self._row_group, self._n_groups, self._sel_fe_priors()
            )
        return CountPanelFE(groups=groups, D_tau=self._D_tau)

    @property
    def _sel_nonintercept_indices(self) -> list[int]:
        """Non-constant binary columns, without the Mundlak group means."""
        skip = set(getattr(self, "_sel_mundlak_names", ()))
        out = []
        for j, name in enumerate(self._sel_feature_names):
            col = self._Z[:, j]
            if name in skip or name.lower() == "intercept" or np.allclose(col, col[0]):
                continue
            out.append(j)
        return out

    def _effects_at(self, g: int, zero: bool) -> tuple[np.ndarray, np.ndarray]:
        """One part's effects at draw ``g``, ``(inner, outer)`` (summary mean if
        not stored): ``D_g c`` before the filter and ``D_τ τ`` after it."""
        post = self._idata.posterior
        inner = np.zeros(self._n_groups * self._T_count)
        outer = np.zeros_like(inner)
        if self._fe_groups:
            name = self._effect_name(zero=zero)
            if name in post.data_vars:
                c = self._flat_draw(name)[g]
            else:
                c = self._idata[self._effect_name("_summary", zero)]["mean"].values
            inner += np.asarray(c)[self._row_group]
        if self._fe_periods:
            outer += self._D_tau @ self._flat_draw(self._time_name(zero=zero))[g]
        return inner, outer

    # ------------------------------------------------------------------
    # Posterior expectations and prediction
    # ------------------------------------------------------------------

    def positive_mean(self, draws: Optional[int] = _SUMMARY_DRAWS) -> np.ndarray:
        """Posterior mean of ``E[y | y > 0] = μ / (1 − p₀)`` for every cell."""
        return self._mean_over_draws(lambda es, ec, a: _truncated_mean(ec, a), draws)

    def _fitted_mean_from_posterior(self) -> np.ndarray:
        """Posterior mean of ``E[y] = π · μ / (1 − p₀)``, averaged over draws."""
        return self._mean_over_draws(
            lambda es, ec, a: _expit(es) * _truncated_mean(ec, a)
        )

    def posterior_predictive(
        self,
        n_draws: Optional[int] = None,
        random_seed: Optional[int] = None,
    ) -> np.ndarray:
        """Posterior-predictive counts: ``d ~ Bern(π)``, ``y | d = 1 ~ tNB(μ, α)``.

        Returns an array of shape ``(n_draws, n_obs)``.
        """
        self._require_fit()
        alpha = self._flat_draw("alpha")
        total = alpha.shape[0] if n_draws is None else min(int(n_draws), alpha.shape[0])
        rng = np.random.default_rng(random_seed)
        out = None
        for g in range(total):
            eta_sel, eta_cnt = self._part_etas(g)
            mu = np.exp(np.clip(eta_cnt, -30.0, 30.0))
            positive = rng.random(mu.size) < _expit(eta_sel)
            y = np.zeros(mu.size)
            if positive.any():
                y[positive] = _draw_truncated_nb(rng, mu[positive], float(alpha[g]))
            if out is None:
                out = np.empty((total, mu.size))
            out[g] = y
        return out
