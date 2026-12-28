r"""NumPy chain of the Gaussian panels with random unit effects.

One sweep, on the reduced model of :mod:`._model`:

1. The covariance parameters :math:`x` (the spatial parameter,
   :math:`\log\sigma`, :math:`\lambda_\alpha`, :math:`\log\sigma_\alpha`), jointly
   by one Metropolis–Hastings step with the effects and :math:`\beta` integrated
   out.  The proposal is an independent multivariate *t* at the mean and
   covariance of the warmup draws, on the real line, after a short random walk
   that starts them.
2. With a lag, :math:`\rho` by a slice, the effects and :math:`\beta` still
   integrated out: its density is a quadratic and the log-determinant.
3. :math:`\beta` with the effects integrated out, then the effects.
4. :math:`\sigma^2`, the spatial-error parameter, :math:`\lambda_\alpha` and
   :math:`\sigma_\alpha`, each given the effects, and :math:`\sigma_\alpha` once
   more with the standardized effects :math:`\alpha / \sigma_\alpha` held.

Steps 2 to 4 alone are a Gibbs sampler with one factorization of :math:`P` per
sweep.  It mixes well when the periods inform each unit's effect, and slowly
when they do not: at :math:`T = 2` and :math:`\sigma_\alpha = 0.3\sigma` the
effective draws of :math:`\lambda_\alpha` are 1% of the sweeps, since the effects
carry the values that drew them.  Step 1 integrates them out for one more
factorization, which raises that to about 20%.  Steps 2 to 4 keep the chain
moving where the proposal fits badly.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular

from .._utils._slice import SliceWidthState, slice_sample_1d_adaptive
from .._utils._spatial_normal import CholmodFactor
from . import _model as M


def _solve_lower(L, B):
    return solve_triangular(L, B, lower=True, check_finite=False)


class Precision:
    """``P`` factored at one value of the covariance parameters.

    A multiple of the identity when ``pattern`` is ``None``.
    """

    def __init__(self, pattern: sp.csc_matrix | None, N: int):
        self.pattern, self.N = pattern, N
        self.factor = None if pattern is None else CholmodFactor(pattern)
        self.scale = 1.0

    def factorize(self, value) -> None:
        if self.factor is None:
            self.scale = float(value)
            return
        p = self.pattern
        self.factor.factorize(sp.csc_matrix((value, p.indices, p.indptr), p.shape))

    def solve(self, B):
        return B / self.scale if self.factor is None else self.factor.solve(B)

    def logdet(self) -> float:
        if self.factor is None:
            return self.N * np.log(self.scale)
        return self.factor.logdet()

    def noise(self, rng) -> np.ndarray:
        """A draw of ``N(0, P⁻¹)``."""
        if self.factor is None:
            return rng.standard_normal(self.N) / np.sqrt(self.scale)
        return self.factor.sample(np.zeros(self.N), rng=rng)


class Evaluation:
    """The model at one ``x``: the integrals, their log density, and ``P``'s factor."""

    def __init__(self, spec: M.Spec, data: dict, pattern):
        self.spec, self.data = spec, data
        self.P = Precision(pattern, spec.N)

    def at(self, x: np.ndarray, logdet) -> "Evaluation":
        """Move to ``x``."""
        spec, d = self.spec, self.data
        self.x, self.v = x, M.values(spec, x, np)
        self.P.factorize(M.precision(spec, d, self.v))
        self.PinvG = self.P.solve(M.filtered(d["G"], self.v.par))
        self.fit = M.marginal(
            spec, d, self.v, self.PinvG, self.P.logdet(), np, _solve_lower
        )
        self.log_density = M.log_likelihood(
            spec, self.v, x, self.fit, logdet, np
        ) + M.log_prior(spec, d, self.v, x, np)
        return self


class PanelChain:
    """One chain, for :func:`~.._utils._sweeps.run_sweep_chains`.

    ``logdet`` is one period's ``log|I - rW|``, ``None`` for a model that reads
    no spatial parameter.
    """

    def __init__(self, spec, data, pattern, W, x0, logdet, rng):
        self.spec, self.d, self.W, self.rng = spec, data, W, rng
        self.logdet = logdet
        self.x = x0.copy()
        self.now = Evaluation(spec, data, pattern)
        self.new = Evaluation(spec, data, pattern)
        self.at = {name: j for j, name in enumerate(spec.names)}
        self.widths = {
            j: SliceWidthState(w=0.1 if name.startswith("log") else 0.2)
            for name, j in self.at.items()
        }
        q = len(spec.names)
        self.mean = M.to_free(self.x, data, np)
        self.cov, self.count = 0.01 * np.eye(q), 0.0
        self.beta, self.effects = np.zeros(spec.k), np.zeros(spec.N)

    @property
    def par(self) -> float:
        return self.x[self.at["par"]]

    @property
    def lam(self) -> float:
        return self.x[self.at["lam"]]

    def set_logdet(self, logdet) -> None:
        """Use ``logdet`` from here on, one period of it."""
        self.logdet = logdet.repeated(1).value

    def _slice(self, name: str, log_density) -> None:
        j = self.at[name]
        self.x[j] = slice_sample_1d_adaptive(
            log_density,
            self.x[j],
            self.d["lo"][j],
            self.d["hi"][j],
            width_state=self.widths[j],
            rng=self.rng,
        )[0]

    def sweep(self, tuning: bool) -> None:
        """One sweep of the module docstring."""
        self._covariance_step()
        self._linear_step()
        self._conditional_step()
        if tuning:
            u = M.to_free(self.x, self.d, np)
            self.mean, self.cov, self.count = M.adapt_proposal(
                self.mean, self.cov, self.count, u
            )

    def _covariance_step(self) -> None:
        """``x`` with the effects and ``β`` integrated out; ``now`` is where it lands."""
        d, rng = self.d, self.rng
        q = self.x.size
        u = M.to_free(self.x, d, np)
        L = np.linalg.cholesky(self.cov + 1e-12 * np.eye(q))
        z = rng.standard_normal(q)
        if self.count > M.WALK_SWEEPS:
            nu = M.PROPOSAL_NU
            z = z / np.sqrt(rng.chisquare(nu) / nu)
            old = _solve_lower(L, u - self.mean)
            u_new = self.mean + L @ z
            log_ratio = M.proposal_log_density(old, np) - M.proposal_log_density(z, np)
        else:
            u_new, log_ratio = u + (2.38 / np.sqrt(q)) * (L @ z), 0.0
        x_new, jac_new = M.from_free(u_new, d, np)
        _, jac = M.from_free(u, d, np)
        self.now.at(self.x, self.logdet)
        self.new.at(x_new, self.logdet)
        log_ratio += self.new.log_density - self.now.log_density + jac_new - jac
        self.accepted = np.log(rng.random()) < log_ratio
        if self.accepted:
            self.now, self.new = self.new, self.now
            self.x = x_new

    def _linear_step(self) -> None:
        """``ρ`` with a lag, then ``β``, then the effects, all from ``now``."""
        spec, now, rng = self.spec, self.now, self.rng
        par, v = 0.0, np.ones(spec.lead + 1)
        if spec.process == "lag":
            q1, q2 = M.lag_quadratic(now.fit.R)
            self._slice(
                "par",
                lambda r: M.jacobian(spec, r, self.logdet, np) + r * (q1 + r * q2),
            )
            par = v[2] = self.par
            v[2] = -par
        h = now.fit.H @ v
        self.beta = solve_triangular(
            now.fit.L, h + rng.standard_normal(spec.k), lower=True, trans="T"
        )
        self.coef = M.coefficients(spec, par, self.beta, np)
        mean = (spec.T / now.v.s2) * (now.PinvG @ self.coef)
        self.effects = mean + now.P.noise(rng)

    def _conditional_step(self) -> None:
        """The scales and the filters' parameters given the effects and ``β``."""
        spec, d, x, at = self.spec, self.d, self.x, self.at
        a = self.effects
        Wa = self.W @ a if spec.sparse else None
        par = x[at["par"]] if spec.process == "error" else 0.0
        terms = M.residual_terms(spec, d, self.coef, a, Wa)
        s2 = (d["b"] + 0.5 * M.residual_ss(terms, par)) / self.rng.gamma(
            d["a"] + 0.5 * spec.N * spec.T
        )
        x[at["log_sigma"]] = 0.5 * np.log(s2)
        if spec.process == "error":
            self._slice(
                "par",
                lambda r: (
                    M.jacobian(spec, r, self.logdet, np)
                    - 0.5 * M.residual_ss(terms, r) / s2
                ),
            )
            par = self.par

        own = M.effect_terms(a, Wa if spec.spatial else None)
        if spec.spatial:
            sd2 = np.exp(2.0 * x[at["log_sd"]])
            self._slice(
                "lam", lambda r: self.logdet(r) - 0.5 * M.filtered(own, r) / sd2
            )
        ss = M.filtered(own, self.lam if spec.spatial else 0.0)
        self._slice(
            "log_sd",
            lambda s: (
                -spec.N * s
                - 0.5 * ss * np.exp(-2.0 * s)
                + M.log_prior_sd(spec, d, s, np)
            ),
        )
        # The effects' sd again, the standardized effects held instead of the effects.
        old = x[at["log_sd"]]
        _, cross, square = (M.filtered(t, par) for t in terms)

        def rescaled(s):
            r = np.exp(s - old)
            return r * (cross - 0.5 * r * square) / s2 + M.log_prior_sd(spec, d, s, np)

        self._slice("log_sd", rescaled)
        self.effects = a * np.exp(x[at["log_sd"]] - old)

    def draw(self, pointwise: bool) -> dict:
        """The current parameters and effects."""
        out = {
            "beta": self.beta,
            "sigma": np.exp(self.x[self.at["log_sigma"]]),
            "unit_effect": self.effects,
            "unit_effect_sd": np.exp(self.x[self.at["log_sd"]]),
        }
        if self.spec.process:
            out["rho" if self.spec.process == "lag" else "lam"] = self.par
        if self.spec.spatial:
            out["unit_effect_lam"] = self.lam
        return out
