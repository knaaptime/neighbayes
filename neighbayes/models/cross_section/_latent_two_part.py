r"""The latent SAR hurdle and zero-inflated negative binomial.

The unmarked ``SARHurdleNegBin`` and ``SARZINB`` pair a latent SAR
logit zero part with a latent SAR negative binomial count part,

.. math::
    (I - \rho_z W_z)u = Z\gamma + \varepsilon_z, \qquad
    (I - \rho W)\eta = X\beta + \varepsilon,

each part's own disturbance (logistic, log-gamma) propagated by its filter.
The hurdle's :math:`u_i > 0` is a positive count, which is then
:math:`\mathrm{Poisson}(e^{\eta_i})` truncated at zero; the zero-inflated
model's is an active unit, whose count is :math:`\mathrm{Poisson}(e^{\eta_i})`.
The sampler is :mod:`neighbayes.samplers.two_part_latent`.

A panel stacks ``T`` periods time-first, each part's filter acting within
periods.  The count part takes the latent NB panel's effects (random unit
effects inside its filter, period effects as columns of ``X``); the hurdle's
zero part takes its own, the zero-inflated model's none, as in their reduced
forms.

The link-scale impacts are the reduced form's formulas, since
:math:`\partial E u / \partial z' = S_z\gamma` and :math:`\partial E\eta /
\partial x' = S\beta`.  Probabilities, means and predictions are posterior
expectations: each posterior draw's are averaged over fresh disturbances, and
the draws averaged.
"""

from __future__ import annotations

from functools import cached_property
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..._lazy_deps import xr
from ...samplers import two_part_latent as _two_part_latent  # noqa: F401
from ...samplers._utils._idata import gibbs_to_inference_data
from ...samplers._utils._latent_loglik import log_gamma_noise
from ...samplers._utils._sparsax_utils import CachedSparseSolver
from .._mixins._two_part import _SUMMARY_DRAWS, PART_SCALES
from ._latent import _OUTCOME_SIMS, period_columns, stacked_columns

#: Fresh disturbance vectors per posterior draw in the simulated summaries.
_SUMMARY_SIMS = 64


def _truncated_mean(lam: np.ndarray) -> np.ndarray:
    """``lam / (1 - e^{-lam})``, the mean of a Poisson count truncated at zero."""
    q = -np.expm1(-lam)
    return np.where(lam < 1e-8, 1.0 + 0.5 * lam, lam / np.where(q > 0, q, 1.0))


def _truncated_remainder(lam: np.ndarray) -> np.ndarray:
    r"""``lam − lam g'(lam)``, ``g`` the truncated Poisson's mean: bounded, at most ``lam/2``.

    :math:`\lambda e^{-\lambda}(\lambda - q)/q^2` with :math:`q = 1 - e^{-\lambda}`,
    by series at small :math:`\lambda`; it vanishes as :math:`\lambda` grows.
    """
    q = -np.expm1(-lam)
    qs = np.where(lam < 1e-2, 1.0, q)
    closed = lam * np.exp(-lam) * (lam - qs) / (qs * qs)
    return np.where(lam < 1e-2, lam * (0.5 - lam / 6.0), closed)


def _with_periods(X: np.ndarray, priors, D_tau: np.ndarray, fp: dict):
    """``X`` with the period dummies appended, under their own prior."""
    from dataclasses import replace

    from ...samplers._utils._beta_prior import append_independent

    k, n_tau = X.shape[1], D_tau.shape[1]
    mu = np.r_[
        np.broadcast_to(priors.beta_mu, (k,)), np.full(n_tau, fp["time_effect_mu"])
    ]
    sd = np.r_[
        np.broadcast_to(priors.beta_sigma, (k,)),
        np.full(n_tau, fp["time_effect_sigma"]),
    ]
    # The period effects' prior is independent of β's.
    cov = append_independent(getattr(priors, "beta_cov", None), sd[k:])
    return np.hstack([X, D_tau]), replace(
        priors, beta_mu=mu, beta_sigma=sd, beta_cov=cov
    )


def _draw_truncated_poisson(rng, lam: np.ndarray) -> np.ndarray:
    """Zero-truncated Poisson draws, exactly: the first event's time given one by
    time 1, then a Poisson count over the rest of the interval."""
    lam = np.maximum(lam, 1e-300)
    t = -np.log1p(rng.random(lam.shape) * np.expm1(-lam)) / lam
    return 1 + rng.poisson(lam * np.clip(1.0 - t, 0.0, 1.0))


def _probe_start(probes, tune: int, backend: str):
    """The log-determinant a part's warmup starts on, from its probe check."""
    if backend == "jax":
        return "cheb", probes.initial(tune, jax=True).params
    probes.initial(tune)
    return probes.period_fn()


def _zero_par(chain) -> float:
    return chain.zero.par


def _count_par(chain) -> float:
    return chain.count.par


def _set_zero_logdet(chain, fn) -> None:
    chain.set_logdet(fn, zero=True)


def _set_count_logdet(chain, fn) -> None:
    chain.set_logdet(fn, zero=False)


def _summary(chain) -> dict:
    return chain.summary()


class LatentTwoPartMixin:
    """Gibbs fit, log-likelihood and simulated summaries of the latent two-part models.

    The host sets ``_two_part`` (``"hurdle"`` or ``"zinb"``) and
    ``_zero_effects`` (whether a panel's zero part takes effects), and
    implements :meth:`_latent_two_part_priors`.
    """

    _two_part: str
    _zero_effects: bool

    def _latent_two_part_priors(self):
        """``(count priors, zero priors)`` for the sampler."""
        raise NotImplementedError

    def _build_pymc_model_latent(self):
        raise NotImplementedError(
            f"{type(self).__name__}'s latent model is fitted by Gibbs sampling: its "
            "likelihood integrates both parts' propagated disturbances over all n "
            "locations at once, which no NUTS model evaluates.  Pass latent=False "
            "for the reduced form, which NUTS fits."
        )

    # ------------------------------------------------------------------
    # Panel
    # ------------------------------------------------------------------

    @property
    def _latent_T(self) -> int:
        return int(self._T) if self._is_panel else 1

    def _part_effects(self, zero: bool) -> tuple[bool, bool]:
        """Whether one part has ``(period, unit)`` effects."""
        on = self._is_panel and (self._zero_effects or not zero)
        return (
            on and getattr(self, "_fe_periods", False),
            on and getattr(self, "_fe_groups", False),
        )

    def _latent_blocks(self):
        """``(X, priors, Z, priors_zero)``: each part's design, then its period dummies."""
        priors, priors_zero = self._latent_two_part_priors()
        X = np.ascontiguousarray(self._X, dtype=np.float64)
        Z = np.ascontiguousarray(self._Z, dtype=np.float64)
        if self._part_effects(zero=False)[0]:
            X, priors = _with_periods(X, priors, self._D_tau, self._count_fe_priors())
        if self._part_effects(zero=True)[0]:
            Z, priors_zero = _with_periods(
                Z, priors_zero, self._D_tau, self._sel_fe_priors()
            )
        return X, priors, Z, priors_zero

    def _part_level_shift(self, zero: bool) -> float:
        """One part's time-effects term, ``T`` or 0 (see ``LatentMixin._latent_level_shift``)."""
        if not self._part_effects(zero)[0]:
            return 0.0
        if zero and self._W_zero_sparse is not self._W_sparse:
            rows = np.asarray(self._W_zero_sparse.sum(axis=1)).ravel()
            row_std = bool(np.allclose(rows[rows != 0], 1.0))
        else:
            row_std = self._W_row_standardized()
        return float(self._latent_T) if row_std else 0.0

    def _latent_unit_effects(self, zero: bool):
        """One part's random unit effects for the sampler, or ``None``."""
        if not self._part_effects(zero)[1]:
            return None
        from ...samplers.negbin_latent._core import UnitEffects

        fp = self._sel_fe_priors() if zero else self._count_fe_priors()
        return UnitEffects(
            group=np.asarray(self._row_group),
            n_groups=int(self._n_groups),
            mu=fp["effect_mu"],
            sd_scale=fp["effect_sd_scale"],
        )

    def _latent_stack(self, W) -> sp.csr_matrix:
        """A period's weights on the stack, ``I_T ⊗ W``."""
        W = sp.csr_matrix(W)
        T = self._latent_T
        return sp.kron(sp.identity(T, format="csr"), W, format="csr") if T > 1 else W

    def _part_systematic(self, zero: bool, g: Optional[int] = None) -> np.ndarray:
        """One part's systematic term, effects included: ``(G, n T)``, or ``(n T,)`` at draw ``g``."""
        pre = "_zero" if zero else ""

        def draws(name):
            v = self._flat_draw(name)
            return v if g is None else v[g]

        out = draws(f"beta{pre}") @ (self._Z if zero else self._X).T
        periods, units = self._part_effects(zero)
        if periods:
            out = out + draws(self._time_name(zero=zero)) @ self._D_tau.T
        if units:
            out = out + draws(self._effect_name(zero=zero))[..., self._row_group]
        return out

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def _latent_two_part_probes(self):
        """The count and zero parts' probe checks, or ``(None, None)``.

        Each is a :class:`~neighbayes._logdet._probe_check.WarmupProbes` when the
        log-determinant is stochastic; parts on one W share one.
        """
        b = self._logdet_bounds
        if b.method != "stoch_cheb" or not self.logdet_adapt:
            return None, None
        from ..._logdet._probe_check import WarmupProbes

        def probes(W):
            return WarmupProbes(
                W.tocsr(), T=self._latent_T, rho_min=b.rho_min, rho_max=b.rho_max
            )

        count = probes(self._W_sparse)
        return count, count if self._same_W else probes(self._W_zero_sparse)

    def _latent_logdets(self, backend: str):
        """The count and zero parts' log-determinants for ``backend``."""
        from ..._logdet import make_logdet_numpy_fn

        b = self._logdet_bounds
        parts = [(self._W_sparse, self._logdet_eigs)]
        parts.append(parts[0] if self._same_W else (self._W_zero_sparse, None))
        if backend == "jax":
            from ..._logdet._jax import logdet_jax_params

            return [
                logdet_jax_params(
                    W.tocsr(),
                    b.method,
                    b.rho_min,
                    b.rho_max,
                    eigs=eigs if b.method == "eigenvalue" else None,
                )
                for W, eigs in parts
            ]
        return [
            make_logdet_numpy_fn(
                W.tocsr(),
                eigs,
                method=b.method,
                rho_min=b.rho_min,
                rho_max=b.rho_max,
                T=1,
            )
            for W, eigs in parts
        ]

    def _fit_gibbs_latent(
        self,
        *,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        thin: int = 1,
        n_jobs: int = -1,
        progressbar: bool = True,
        backend: str = "numpy",
        slice_width: float = 0.4,
        log_likelihood: bool = False,
    ) -> xr.DataTree:
        """Sample both parts by the joint Gibbs sweep.

        ``log_likelihood`` stores each observation's likelihood with both
        parts' latent values integrated out, for ``az.loo``.
        """
        from ...samplers.negbin_latent._core import zero_set_logdet

        X, priors, Z, priors_zero = self._latent_blocks()
        y = np.asarray(self._y, dtype=np.float64)
        W = self._W_sparse.tocsr()
        b = self._logdet_bounds
        zero = y.reshape(self._latent_T, -1) == 0
        zero_logdet = zero_set_logdet(W, zero, b.method, b.rho_min, b.rho_max)
        W_zero = self._W_zero_sparse.tocsr()
        rng = np.random.default_rng(random_seed)
        seeds = [int(s) for s in rng.integers(0, 2**31, size=chains)]
        probes, probes_zero = self._latent_two_part_probes()
        self._fitted_probes, self._fitted_probes_zero = probes, probes_zero
        if probes is None:
            logdet, logdet_zero = self._latent_logdets(backend)
        else:
            logdet = _probe_start(probes, tune, backend)
            logdet_zero = (
                logdet
                if probes_zero is probes
                else _probe_start(probes_zero, tune, backend)
            )
        common = dict(
            model=self._two_part,
            y=y,
            X=X,
            Z=Z,
            W=W,
            W_zero=W_zero,
            priors=priors,
            priors_zero=priors_zero,
            draws=draws,
            tune=tune,
            thin=thin,
            slice_width=slice_width,
            store_latent=log_likelihood,
            T=self._latent_T,
            unit_effects=self._latent_unit_effects(zero=False),
            unit_effects_zero=self._latent_unit_effects(zero=True),
            level_shift=self._part_level_shift(zero=False),
            level_shift_zero=self._part_level_shift(zero=True),
            zero_logdet=zero_logdet,
            offset=getattr(self, "_offset", None),
        )
        if backend == "jax":
            from ...samplers.two_part_latent._jax import run_chains_jax_latent_two_part

            results = run_chains_jax_latent_two_part(
                **common,
                logdet=logdet,
                logdet_zero=logdet_zero,
                seeds=seeds,
                progressbar=progressbar,
                probes=probes,
                probes_zero=probes_zero,
            )
        else:
            from ...samplers._utils._sweeps import (
                probe_sweep_midpoint,
                run_sweeps_with_midpoint,
            )
            from ...samplers.two_part_latent._core import make_chain

            build = {
                key: common[key]
                for key in common
                if key not in ("draws", "tune", "thin", "store_latent")
            }

            def _make_chain(chain_rng):
                return make_chain(
                    **build,
                    logdet_fn=logdet,
                    logdet_zero_fn=logdet_zero,
                    rng=chain_rng,
                )

            midpoint = None
            if probes is not None:
                midpoint = probe_sweep_midpoint(
                    [
                        (probes_zero, _zero_par, _set_zero_logdet),
                        (probes, _count_par, _set_count_logdet),
                    ]
                )
            results = run_sweeps_with_midpoint(
                _make_chain,
                seeds=seeds,
                draws=draws,
                tune=tune,
                thin=thin,
                midpoint=midpoint,
                store_latent=log_likelihood,
                finish=_summary,
                n_jobs=n_jobs,
                progressbar=progressbar,
                model_type=type(self).__name__,
            )
        idata = self._latent_two_part_idata(results, log_likelihood)
        if probes is not None:
            post = idata.posterior
            probes.record(idata, post["rho"].values)
            if probes_zero is not probes:
                probes_zero.record(idata, post["rho_zero"].values, suffix="_zero")
        return idata

    def _latent_two_part_idata(self, results, log_likelihood: bool) -> xr.DataTree:
        def stack(name):
            return np.stack([np.asarray(r[name]) for r in results], axis=0)

        post = {name: stack(name) for name in ("rho_zero", "rho", "alpha")}
        coords = {
            "coefficient_zero": list(self._sel_feature_names),
            "coefficient": list(self._feature_names),
            "obs_id": list(range(len(self._y))),
        }
        dims = {
            "beta_zero": ["coefficient_zero"],
            "beta": ["coefficient"],
            "obs": ["obs_id"],
        }
        for zero, names in (
            (True, self._sel_feature_names),
            (False, self._feature_names),
        ):
            pre = "_zero" if zero else ""
            block = stack(f"beta{pre}")
            post[f"beta{pre}"] = block[..., : len(names)]
            periods, units = self._part_effects(zero)
            if periods:
                name = self._time_name(zero=zero)
                post[name] = block[..., len(names) :]
                coords["time"] = self._period_labels
                dims[name] = ["time"]
            if units:
                index = self._effect_index
                post[self._effect_name(zero=zero)] = stack(f"unit_effect{pre}")
                post[self._effect_name("_sd", zero)] = stack(f"unit_effect_sd{pre}")
                coords[index] = list(range(self._n_groups))
                dims[self._effect_name(zero=zero)] = [index]
        if self._two_part == "zinb":
            mean = np.mean([r["structural_prob"] for r in results], axis=0)
            second = np.mean(
                [
                    r["structural_prob_sd"] ** 2 + r["structural_prob"] ** 2
                    for r in results
                ],
                axis=0,
            )
            self._latent_structural = (mean, np.sqrt(np.maximum(second - mean**2, 0)))
        idata = gibbs_to_inference_data(
            posterior_samples=post,
            log_likelihood=(
                {"obs": self._latent_two_part_loglik(results)}
                if log_likelihood
                else None
            ),
            observed_data={"obs": self._y_int},
            coords=coords,
            dims=dims,
        )
        self._idata = idata
        return idata

    def _latent_two_part_loglik(self, results) -> np.ndarray:
        r"""``(chains, draws, n)``: each observation's likelihood, latent values integrated out.

        With the parts' conditionals :math:`P_1 = P(u_i > 0 \mid u_{-i})` and
        :math:`C = \int p(y_i \mid \eta_i)\, p(\eta_i \mid \eta_{-i})\,
        d\eta_i`, the hurdle's is :math:`P_1 C` for a positive count and
        :math:`1 - P_1` for a zero, the zero-inflated model's :math:`P_1 C`
        and :math:`(1 - P_1) + P_1 C`.
        """
        from scipy.special import gammaln

        from ...samplers._utils._latent_loglik import (
            LOGIT,
            NEGBIN,
            POISSON,
            TRUNCATED,
            UNOBSERVED,
            integrated_loglik,
        )
        from ...samplers.negbin_latent._core import filter_columns

        y = np.asarray(self._y, dtype=np.float64)
        n = y.size
        pos = y > 0
        X, _, Z, _ = self._latent_blocks()
        W = self._latent_stack(self._W_sparse)
        W_zero = self._latent_stack(self._W_zero_sparse)
        cols, cols_zero = filter_columns(W), filter_columns(W_zero)
        group = getattr(self, "_row_group", None)

        def systematic(r, zero):
            pre = "_zero" if zero else ""
            out = np.asarray(r[f"beta{pre}"]) @ (Z if zero else X).T
            if self._part_effects(zero)[1]:
                out = out + np.asarray(r[f"unit_effect{pre}"])[:, group]
            return out

        hurdle = self._two_part == "hurdle"
        kind = (
            np.where(pos, TRUNCATED, UNOBSERVED) if hurdle else np.full(n, POISSON)
        ).astype(np.int8)
        lgy = gammaln(y + 1.0)
        none = np.zeros(n)

        def disturbances(latent, par, mean, Wp):
            return np.ascontiguousarray(
                latent - par[:, None] * np.asarray(Wp @ latent.T).T - mean
            )

        out = []
        for r in results:
            u = np.ascontiguousarray(r["latent_zero"], dtype=np.float64)
            rz = np.asarray(r["rho_zero"], dtype=np.float64)
            ez = disturbances(u, rz, systematic(r, True), W_zero)

            def zero_side(side):
                return integrated_loglik(
                    u, ez, side, *cols_zero, rz, np.ones_like(rz), LOGIT, none, kind
                )

            eta = np.ascontiguousarray(r["latent"], dtype=np.float64)
            rc = np.asarray(r["rho"], dtype=np.float64)
            e = disturbances(eta, rc, systematic(r, False), W)
            alpha = np.asarray(r["alpha"], dtype=np.float64)
            count = integrated_loglik(
                eta,
                e,
                y,
                *cols,
                rc,
                alpha,
                NEGBIN,
                lgy,
                kind,
                getattr(self, "_offset", None),
            )
            if hurdle:
                out.append(zero_side(pos.astype(np.float64)) + count)
            else:
                p1, p0 = zero_side(np.ones(n)), zero_side(none)
                out.append(np.where(pos, p1 + count, np.logaddexp(p0, p1 + count)))
        return np.stack(out)

    # ------------------------------------------------------------------
    # Impacts
    # ------------------------------------------------------------------

    def _two_part_effects(self, equation: str, scale: Optional[str]):
        if self._design != "latent":
            return super()._two_part_effects(equation, scale)
        link, outcome = PART_SCALES[equation]
        if scale in (None, link):
            return self._compute_impacts_posterior(equation=equation)
        if scale != outcome:
            raise ValueError(
                f"scale must be {link!r} or {outcome!r} for equation {equation!r}."
            )
        direct, total = self._latent_part_effects(equation)
        return direct, total - direct, total

    def _latent_part_effects(self, equation: str, n_mc: int = _OUTCOME_SIMS):
        r"""Posterior draws ``(direct, total)`` of one part's outcome-scale effects.

        The zero part's outcome is :math:`P(u_i > 0)`, by Monte Carlo
        (:func:`~neighbayes.models.cross_section._latent.latent_outcome_effects`).
        The count part's is the expected count of an active unit,
        :math:`E e^{\eta_i}` (ZINB), in closed form
        (:func:`~neighbayes.models.cross_section._latent_negbin.latent_count_effects`),
        or of a positive count, :math:`E\,g(e^{\eta_i})`, :math:`g` the truncated
        Poisson's mean (hurdle).  That one's weight
        :math:`E[\lambda g'(\lambda)]` is the same closed-form :math:`E\lambda`
        less the mean of a bounded remainder, which Monte Carlo can estimate at
        any :math:`\alpha` and which is at most half of it.
        """
        from ._latent import defined_effects, latent_outcome_effects
        from ._latent_binary import LatentLogitMixin
        from ._latent_negbin import (
            expected_count,
            latent_count_effects,
            log_moment_table,
        )

        post = self.inference_data.posterior
        zero = equation == "zero"
        name = "_zero" if zero else ""
        par = post[f"rho{name}"].values.reshape(-1)
        X = self._Z if zero else self._X
        args = dict(
            par=par,
            beta=post[f"beta{name}"].values.reshape(par.size, X.shape[1]),
            offset=self._part_systematic(zero),
            # A period's weights; the effects act on their stack.
            W=(self._W_zero_sparse if zero else self._W_sparse).tocsr(),
            sar=True,
            ni=list(
                self._sel_nonintercept_indices if zero else self._nonintercept_indices
            ),
            periods=self._latent_T,
        )
        if zero:
            return latent_outcome_effects(
                **args,
                extra={},
                noise=lambda rng, size, params: rng.logistic(size=size),
                weight=LatentLogitMixin._latent_outcome_weight,
                n_mc=n_mc,
            )
        alpha = post["alpha"].values.reshape(-1)
        offset = getattr(self, "_offset", None)
        if self._two_part == "zinb":
            return latent_count_effects(**args, alpha=alpha, count_offset=offset)

        _, log_moments = log_moment_table(args["W"], par, alpha)
        T = self._latent_T
        outer = 0.0 if offset is None else offset  # stacked, n T

        def weight(m, U, E, d, params):
            m = m + outer  # the count's offset, outside the filter
            mean = expected_count(
                m + np.tile(log_moments(np.array([params["draw"]]))[0], T)
            )
            lam = np.exp(np.minimum(m[:, None] + U, 30.0))
            remainder = np.mean(_truncated_remainder(lam), axis=1)
            return np.maximum(mean - remainder, 0.5 * mean)

        return defined_effects(
            *latent_outcome_effects(
                **args,
                extra={"alpha": alpha, "draw": np.arange(par.size)},
                noise=lambda rng, size, params: log_gamma_noise(
                    rng, float(params["alpha"]), size
                ),
                weight=weight,
                n_mc=n_mc,
            )
        )

    # ------------------------------------------------------------------
    # Simulated summaries
    # ------------------------------------------------------------------

    @cached_property
    def _part_solvers(self) -> dict:
        """Each part's one-period filter solver, for the simulated summaries."""
        N = self._W_sparse.shape[0]
        count = CachedSparseSolver([self._W_sparse], N)
        zero = count if self._same_W else CachedSparseSolver([self._W_zero_sparse], N)
        return {"count": count, "zero": zero}

    def _latent_part_sims(
        self, g: int, n_sims: int, rng
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fresh utilities and log-means at posterior draw ``g``, each ``(n T, n_sims)``."""
        n = self._X.shape[0]
        T = self._latent_T
        N = n // T

        def solve(part, par, rhs):
            # Each period's filter: the periods ride along as columns.
            x = self._part_solvers[part].solve([-par], period_columns(rhs, N, T))
            return stacked_columns(x, N, T)

        draw = {name: self._flat_draw(name)[g] for name in ("rho_zero", "rho", "alpha")}
        U = solve(
            "zero",
            float(draw["rho_zero"]),
            self._part_systematic(True, g)[:, None] + rng.logistic(size=(n, n_sims)),
        )
        H = solve(
            "count",
            float(draw["rho"]),
            self._part_systematic(False, g)[:, None]
            + log_gamma_noise(rng, float(draw["alpha"]), (n, n_sims)),
        )
        offset = getattr(self, "_offset", None)
        if offset is not None:
            H = H + offset[:, None]
        return U, H

    def _latent_average(self, fn, draws: Optional[int], seed: int = 0) -> np.ndarray:
        """Posterior mean over ``draws`` draws of ``fn(U, H)`` (simulated parts)."""
        self._require_fit()
        rng = np.random.default_rng(seed)
        idx = self._draw_indices(draws)
        total = 0.0
        for g in idx:
            total = total + fn(*self._latent_part_sims(int(g), _SUMMARY_SIMS, rng))
        return total / len(idx)

    def activation_probabilities(
        self, draws: Optional[int] = _SUMMARY_DRAWS
    ) -> np.ndarray:
        """Posterior mean of each ``P(u > 0)``: an active unit (ZINB), a positive count (hurdle).

        The latent model's averages the propagated disturbances by simulation.
        """
        if self._design != "latent":
            return super().activation_probabilities(draws)
        return self._latent_average(lambda U, H: (U > 0).mean(axis=1), draws)

    def _fitted_mean_from_posterior_latent(self) -> np.ndarray:
        """Posterior mean of ``E[y]``, the propagated disturbances simulated."""
        if self._two_part == "hurdle":
            return self._latent_average(
                lambda U, H: (
                    (U > 0).mean(axis=1)
                    * _truncated_mean(np.exp(np.clip(H, -30, 30))).mean(axis=1)
                ),
                _SUMMARY_DRAWS,
            )
        return self._latent_average(
            lambda U, H: (
                (U > 0).mean(axis=1) * np.exp(np.clip(H, -30, 30)).mean(axis=1)
            ),
            _SUMMARY_DRAWS,
        )

    def _posterior_predictive_latent(
        self,
        n_draws: Optional[int] = None,
        random_seed: Optional[int] = None,
    ) -> np.ndarray:
        """Posterior-predictive counts, ``(n_draws, n_obs)``: one fresh simulation per draw."""
        self._require_fit()
        total = self._flat_draw("alpha").shape[0]
        total = total if n_draws is None else min(int(n_draws), total)
        rng = np.random.default_rng(random_seed)
        out = np.empty((total, self._X.shape[0]))
        for g in range(total):
            U, H = self._latent_part_sims(g, 1, rng)
            lam = np.exp(np.clip(H[:, 0], -30.0, 30.0))
            on = U[:, 0] > 0
            y = np.zeros(lam.size)
            if self._two_part == "hurdle":
                y[on] = _draw_truncated_poisson(rng, lam[on])
            else:
                y[on] = rng.poisson(lam[on])
            out[g] = y
        return out


class LatentHurdleMixin(LatentTwoPartMixin):
    """The latent ``SARHurdleNegBin``: priors and the positive count's mean."""

    _two_part = "hurdle"
    _zero_effects = True

    def _latent_two_part_priors(self):
        from ..priors import BinaryGibbsPriors, ReducedGibbsPriors

        beta_mu, beta_cov = self._hurdle_beta_cov(self._X, self._feature_names)
        gamma_mu, gamma_cov = self._hurdle_gamma_cov(self._Z, self._sel_feature_names)
        a_sigma, a_nu, a_fixed = self._hurdle_alpha()
        lo, hi = self._bounds()
        lo_z, hi_z = self._bounds(zero=True)
        return (
            ReducedGibbsPriors(
                beta_mu=beta_mu,
                beta_sigma=np.sqrt(np.diag(beta_cov)),
                beta_cov=beta_cov,
                alpha_sigma=a_sigma,
                alpha_nu=a_nu,
                alpha_fixed=a_fixed,
                rho_lower=lo,
                rho_upper=hi,
            ),
            BinaryGibbsPriors(
                beta_mu=gamma_mu,
                beta_sigma=np.sqrt(np.diag(gamma_cov)),
                beta_cov=gamma_cov,
                rho_lower=lo_z,
                rho_upper=hi_z,
            ),
        )

    def positive_mean(self, draws: Optional[int] = _SUMMARY_DRAWS) -> np.ndarray:
        """Posterior mean of ``E[y | y > 0]`` for every unit.

        The latent model's is the truncated Poisson's mean averaged over the
        propagated gamma disturbances, by simulation.
        """
        if self._design != "latent":
            return super().positive_mean(draws)
        return self._latent_average(
            lambda U, H: _truncated_mean(np.exp(np.clip(H, -30, 30))).mean(axis=1),
            draws,
        )


class LatentZINBMixin(LatentTwoPartMixin):
    """The latent ``SARZINB``: priors and the zeros' attribution."""

    _two_part = "zinb"
    _zero_effects = False

    def _latent_two_part_priors(self):
        from ..priors import BinaryGibbsPriors, ReducedGibbsPriors

        p = self._zinb_priors()
        return (
            ReducedGibbsPriors(
                beta_mu=p.beta_mu,
                beta_sigma=p.beta_sigma,
                beta_cov=p.beta_cov,
                alpha_sigma=p.alpha_sigma,
                alpha_nu=p.alpha_nu,
                alpha_fixed=p.alpha_fixed,
                rho_lower=p.rho_lower,
                rho_upper=p.rho_upper,
            ),
            BinaryGibbsPriors(
                beta_mu=p.gamma_mu,
                beta_sigma=p.gamma_sigma,
                beta_cov=p.gamma_cov,
                rho_lower=p.lam_lower,
                rho_upper=p.lam_upper,
            ),
        )

    def zero_attribution(self, draws: Optional[int] = _SUMMARY_DRAWS) -> dict:
        """Posterior split of each observed zero into structural and sampling.

        The latent model's is the sampler's: the average, over the sweeps after
        warmup, of each zero's conditional probability that its unit is
        inactive (``draws`` does not apply).
        """
        if self._design != "latent":
            return super().zero_attribution(draws)
        self._require_fit()
        mean, sd = self._latent_structural
        return {
            "structural_prob": mean,
            "structural_prob_sd": sd,
            "sampling_prob": 1.0 - mean,
            "zero_indices": np.flatnonzero(np.asarray(self._y) == 0),
        }
