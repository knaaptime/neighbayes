r"""Gibbs sampler of the unrestricted Gaussian flows, SAR and SEM.

Model: :math:`A(\rho)\,y = X\beta + \varepsilon`, ``A = I_N - W_F``,
:math:`W_F = \rho_d(I\otimes W) + \rho_o(W\otimes I) + \rho_w(W\otimes W)`,
:math:`\varepsilon \sim N(0, \sigma^2 I_N)`, ``N = n²``.

The sampler draws ``ρ`` given ``σ²`` with ``β`` integrated out under its Normal
prior, by MALA with a Laplace metric, then ``β`` and ``σ²`` from their conjugate
conditionals: a blocked draw of ``(ρ, β)`` given ``σ²``.  Integrating ``β`` out
removes the ``ρ``–``β`` coupling that made the conditional step crawl (effective
draws 2% of draws with ``β`` held, about half with it integrated).

The filter is linear in ``ρ``, so the filtered ``y`` and ``X`` are combinations of
their spatial lags, and the lags' triangular factor stands in for every flow
(:class:`_FlowTarget`).  A sweep's cost does not depend on the number of flows.
``log|A|`` and its gradient come from one AAA fit to the
single-``W`` function ``log|I − μW|`` (:mod:`neighbayes._logdet._flow_aaa`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.special import log_ndtr, ndtri_exp

from ...graph import flow_lags
from .._utils._beta_prior import beta_prior_moments, beta_prior_precision
from ._filters import STABILITY_MARGIN, spectrum_corners, stable_start


def _resolve_priors(target) -> None:
    """Fill a flow target's prior fields with their data-scaled defaults
    (Gelman et al.'s full covariance unless ``beta_sigma`` or ``beta_cov`` is
    given) and set ``prior_prec``, the prior precision matrix of ``β``."""
    from ...models._base._shared import gelman_default_beta_cov

    k = target.X.shape[1]
    no_scale = target.beta_sigma is None and target.beta_cov is None
    if target.beta_mu is None or no_scale:
        mu, cov = gelman_default_beta_cov(
            target.y, target.X, [f"x{j}" for j in range(k)]
        )
        target.beta_mu = mu if target.beta_mu is None else target.beta_mu
        if no_scale:
            target.beta_cov = cov
    target.beta_mu, cov = beta_prior_moments(
        target.beta_mu, target.beta_sigma, target.beta_cov, k
    )
    target.beta_sigma = np.sqrt(np.diag(cov))
    target.prior_prec = beta_prior_precision(
        target.beta_mu, target.beta_sigma, target.beta_cov, k
    )[1]
    target.sigma2_alpha = float(target.sigma2_alpha)
    if target.sigma2_beta is None:
        target.sigma2_beta = float(np.var(target.y))
    target.sigma2_beta = float(target.sigma2_beta)


@dataclass
class _FlowTarget:
    r"""``ρ``'s log-posterior given ``σ²``, ``β`` integrated out, and ``β, σ²`` given ``ρ``.

    Let ``Z(ρ)`` be the design (``A X`` for the SEM, ``X`` for the SAR) and ``b₀``
    ``β``'s prior mean.  ``r(ρ) = A y - Z b₀`` and ``Z(ρ)`` are combinations of the
    columns of one matrix ``V = QR`` that ``ρ`` does not enter, and only their
    products matter, so the few rows of ``R`` replace the flows.  With
    ``P = Z'Z + σ² B₀⁻¹`` and ``m = P⁻¹ Z'r``, the Normal prior integrates to

    .. math::
        \log p(\rho \mid \sigma^2) = J\log|A| - \frac{r'r - r'Zm}{2\sigma^2}
            - \tfrac12 \log|P| + \text{const},

    ``β - b₀`` is ``N(m, σ² P⁻¹)`` given ``ρ`` and ``σ²``, and ``σ²`` given both is
    inverse-gamma in ``‖r - Z(β - b₀)‖²``.

    Parameters
    ----------
    W : array or sparse, shape (n, n)
    y : ndarray, shape (n² T,)
        The flows, periods stacked time-first.
    X : ndarray, shape (n² T, k)
    logdet : callable
        ``(ρ_d, ρ_o, ρ_w) -> (value, gradient)`` of one period's ``log|A|``, such as
        :class:`~neighbayes._logdet._flow_aaa.FlowAAALogdet`.
    bounds : (float, float)
        The flat prior's interval for each of the three parameters, which holds
        them where the filter is stable besides.
    jacobian_T, n_eff, jacobian_shift
        A fixed-effects panel's likelihood (Lee & Yu 2010): the Jacobian's
        multiplier (default ``T``), the independent observations ``σ²`` counts
        (default ``n² T``), and the ``m`` of the time effects' term
        ``-m·log(1 - ρ_d - ρ_o - ρ_w)``.
    beta_mu, beta_sigma, beta_cov, sigma2_alpha, sigma2_beta
        The priors of the NUTS build: ``β ~ N(beta_mu, beta_cov)``, or
        ``N(beta_mu, diag(beta_sigma²))`` where only ``beta_sigma`` is given
        (default Gelman et al. 2008's full covariance, scaled to ``y`` and each
        column of ``X``), and ``σ² ~ IG(sigma2_alpha, sigma2_beta)`` (default
        ``IG(2, Var y)``).

    ``ld`` holds ``logdet`` at the last ``ρ`` evaluated.
    """

    W: object
    y: np.ndarray
    X: np.ndarray
    logdet: object
    T: int = 1
    bounds: tuple[float, float] = (-1.0, 1.0)
    jacobian_T: int | None = None
    n_eff: int | None = None
    jacobian_shift: float = 0.0
    beta_mu: np.ndarray | None = None
    beta_sigma: np.ndarray | None = None
    beta_cov: np.ndarray | None = None
    sigma2_alpha: float = 2.0
    sigma2_beta: float | None = None

    def __post_init__(self):
        self.W = sp.csr_matrix(self.W, dtype=np.float64)
        self.corners = spectrum_corners(self.W)
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        self.X = np.asarray(self.X, dtype=np.float64)
        self.Ntot = self.W.shape[0] ** 2 * self.T
        if self.y.size != self.Ntot:
            raise ValueError(f"y has length {self.y.size}, expected n²T = {self.Ntot}.")
        self.jacobian_T = self.T if self.jacobian_T is None else self.jacobian_T
        self.n_eff = self.Ntot if self.n_eff is None else self.n_eff
        _resolve_priors(self)
        self.ld = None
        self.V = self._columns()
        # V'V would do, but squares the ratio of the flows' mean to their errors.
        self.R = np.linalg.qr(self.V, mode="r")

    def __getstate__(self):
        """Without the flows: a chain in a worker process needs only ``R``."""
        return self.__dict__ | {"y": None, "X": None, "V": None}

    def in_bounds(self, rho) -> bool:
        """Whether the prior is positive at ``rho``: inside ``bounds``, and stable."""
        lower, upper = self.bounds
        rho = np.asarray(rho, dtype=np.float64)
        return bool(
            lower <= rho.min()
            and rho.max() <= upper
            and (self.corners @ rho).max() < 1.0 - STABILITY_MARGIN
        )

    def logpost_and_grad(self, rho, sigma2):
        """``(logp, grad3)`` of ``log p(ρ | σ²)``, ``-inf`` outside the prior's region."""
        if not self.in_bounds(rho):
            return -np.inf, np.zeros(3)
        return self.unbounded_logpost_and_grad(rho, sigma2)

    def unbounded_logpost_and_grad(self, rho, sigma2):
        """:meth:`logpost_and_grad` under a prior flat everywhere."""
        self.ld = self.logdet(*rho)
        return self.logpost_cached(rho, sigma2)

    def logpost_cached(self, rho, sigma2):
        """:meth:`logpost_and_grad` with ``ld`` as it stands: ``ρ`` must not have moved."""
        jac, jac_grad = self.jacobian(rho)
        value, grad = self._marginal(rho, sigma2)
        return jac + value, jac_grad + grad

    def jacobian(self, rho):
        """The likelihood's Jacobian and its gradient, from ``ld``.

        ``jacobian_T·log|A|``, less ``m·log(1 - Σρ)`` under time fixed effects,
        whose derivative is ``m / (1 - Σρ)`` in each of the three parameters.
        """
        value, grad = self.ld
        value, grad = self.jacobian_T * value, self.jacobian_T * np.asarray(grad)
        m = self.jacobian_shift
        if m:
            one_minus = 1.0 - float(np.sum(rho))
            value = value - m * np.log(one_minus)
            grad = grad + m / one_minus
        return value, grad

    def _combinations(self, rho):
        """``(c, C)`` such that ``V c = r(ρ)`` and ``V C = Z(ρ)``."""
        k = self.prior_prec.shape[0]
        weights = np.append(1.0, -np.asarray(rho, dtype=np.float64))
        c = np.zeros(self.R.shape[1])
        c[:4] = weights
        # X, and in the SEM its three lags after it.
        blocks = weights if self._filters_X else weights[:1]
        C = np.zeros((c.size, k))
        C[4:] = (blocks[:, None, None] * np.eye(k)).reshape(blocks.size * k, k)
        return c, C

    def _regression(self, rho, sigma2):
        """``r``, ``Z``, ``m`` and ``P``'s Cholesky factor, ``R`` in place of ``V``."""
        c, C = self._combinations(rho)
        r, Z = self.R @ c, self.R @ C
        L = np.linalg.cholesky(Z.T @ Z + sigma2 * self.prior_prec)
        return r, Z, scipy.linalg.cho_solve((L, True), Z.T @ r), L

    def _marginal(self, rho, sigma2):
        """The marginal density's terms besides the Jacobian, and their gradient.

        By the envelope theorem the gradient is ``e'(W_j y - W_j X m)/σ² + tr(P⁻¹
        Z' W_j X)``, ``e = r - Zm``, the ``W_j X`` terms being the SEM's.
        """
        r, Z, m, L = self._regression(rho, sigma2)
        e = r - Z @ m
        value = -0.5 * (r @ e) / sigma2 - np.sum(np.log(np.diag(L)))
        grad = e @ self.R[:, 1:4] / sigma2
        if self._filters_X:
            k = m.size
            lags_X = self.R[:, 4 + k :]
            shrunk = scipy.linalg.cho_solve((L, True), Z.T @ lags_X)
            grad += np.trace(shrunk.reshape(k, 3, k), axis1=0, axis2=2)
            grad -= (e @ lags_X).reshape(3, k) @ m / sigma2
        return value, grad

    def draw_beta_sigma2(self, rho, rng, sigma2):
        """``β | σ², ρ`` under its Normal prior, then ``σ² | β, ρ`` under its own.

        The two priors are independent, so each is drawn from its full conditional.
        ``σ²`` counts ``n_eff`` observations (Lee & Yu's fixed-effects dimension for
        panels).
        """
        r, Z, m, L = self._regression(rho, sigma2)
        z = rng.standard_normal(m.size)
        shift = m + np.sqrt(sigma2) * scipy.linalg.solve_triangular(
            L, z, lower=True, trans="T"
        )
        e = r - Z @ shift
        a_n = self.sigma2_alpha + 0.5 * self.n_eff
        b_n = self.sigma2_beta + 0.5 * (e @ e)
        return self.beta_mu + shift, 1.0 / rng.gamma(a_n, 1.0 / b_n)

    def log_likelihood(self, rho, beta, sigma, jacobian):
        """Each flow's Normal log density, a row per draw, ``jacobian`` spread evenly.

        That is the change of variables' share the PyMC route gives a flow too.
        """
        e = np.empty((len(rho), self.V.shape[1]))
        for i, (r, b) in enumerate(zip(rho, beta, strict=True)):
            c, C = self._combinations(r)
            e[i] = c - C @ (b - self.beta_mu)
        out = e @ self.V.T
        out *= out
        out *= (-0.5 / sigma**2)[:, None]
        out += (jacobian / self.Ntot - np.log(sigma) - 0.5 * np.log(2 * np.pi))[:, None]
        return out


class SARFlowTarget(_FlowTarget):
    """``A(ρ) y = Xβ + ε``."""

    _filters_X = False

    def _columns(self):
        lags = np.column_stack(flow_lags(self.W, self.y, T=self.T))
        return np.hstack([(self.y - self.X @ self.beta_mu)[:, None], lags, self.X])


class SEMFlowTarget(_FlowTarget):
    """``y = Xβ + u``, ``A(λ) u = ε``: the regression of ``A y`` on ``A X``."""

    _filters_X = True

    def _columns(self):
        u = self.y - self.X @ self.beta_mu
        lags = np.column_stack(flow_lags(self.W, u, T=self.T))
        lags_X = flow_lags(self.W, self.X, T=self.T)
        return np.hstack([u[:, None], lags, self.X, *lags_X])


def _laplace_metric(target, rho, sigma2, h=1e-4):
    """The inverse of the collapsed target's negative Hessian at ``rho``, or ``None``.

    The Hessian is a central difference of the exact gradient (six
    log-determinant evaluations); ``None`` where it is not negative definite.
    The differences may step over a bound of the prior, which the density goes
    smoothly past.
    """
    saved = target.ld
    H = np.empty((3, 3))
    for j in range(3):
        step = np.zeros(3)
        step[j] = h
        _, gp = target.unbounded_logpost_and_grad(rho + step, sigma2)
        _, gm = target.unbounded_logpost_and_grad(rho - step, sigma2)
        H[:, j] = (gp - gm) / (2.0 * h)
    target.ld = saved
    H = -0.5 * (H + H.T)
    if not np.all(np.isfinite(H)) or np.any(np.linalg.eigvalsh(H) <= 0.0):
        return None
    return np.linalg.inv(H)


class _BoxNormal:
    """Normal steps for ρ, cut to the box of its prior's bounds.

    Each coordinate is drawn from its Normal given those before it, cut to the
    box, and a step's density is the product of the cut conditionals, so the
    acceptance ratio is exact.  Uncut, a step from beside a bound that binds
    lands outside it almost surely, and the chain stands still.  The coordinates
    go in order of how far ``mode``, the uncut target's, lies past their bounds:
    the one a bound holds is drawn first, and the others follow it.
    """

    def __init__(self, metric, bounds, mode):
        self.lower, self.upper = bounds
        past = np.maximum(self.lower - mode, mode - self.upper)
        self.order = np.argsort(-past / np.sqrt(np.diag(metric)), kind="stable")
        self.L = np.linalg.cholesky(metric[np.ix_(self.order, self.order)])

    def _through(self, mean, scale, draw):
        """The point ``draw(k, at, sd, ...)`` gives coordinate by coordinate, and its log density."""
        x, z, logq = np.empty(3), np.zeros(3), 0.0
        for i, k in enumerate(self.order):
            at, sd = mean[k] + scale * (self.L[i, :i] @ z[:i]), scale * self.L[i, i]
            a, b = (self.lower - at) / sd, (self.upper - at) / sd
            # The mass between them, from the tail that keeps its digits.
            sign = -1.0 if a + b > 0.0 else 1.0
            if sign < 0.0:
                a, b = -b, -a
            log_a, log_b = log_ndtr(a), log_ndtr(b)
            log_mass = log_b + np.log1p(-np.exp(log_a - log_b))
            x[k] = draw(k, at, sign * sd, log_a, log_mass)
            z[i] = (x[k] - at) / sd
            logq -= 0.5 * z[i] ** 2 + log_mass
        return x, logq

    def draw(self, mean, scale, rng):
        """A draw from ``N(mean, scale² metric)``, cut to the box, and its log density."""

        def cut_normal(k, at, sd, log_a, log_mass):
            log_u = np.log1p(-rng.random())
            step = sd * ndtri_exp(np.logaddexp(log_a, log_u + log_mass))
            return min(max(at + step, self.lower), self.upper)

        return self._through(mean, scale, cut_normal)

    def logq(self, x, mean, scale) -> float:
        return self._through(mean, scale, lambda k, *_: x[k])[1]


#: The independence proposal a chain may switch to at the half-tuning metric
#: refresh: a multivariate t with these degrees of freedom, on trial for
#: ``_LAPLACE_T_TRIAL`` iterations, kept when its acceptance there reaches
#: ``_LAPLACE_T_KEEP``.  On rook flows of 49 and 144 units with no bound
#: binding (2026-12-25) it accepts 0.71–0.80 over most of the stable region, for
#: about 12% more effective draws per log-determinant call than MALA, and
#: 0.58–0.69 near its edges, for 0.35 to 1.3 times as many.  Within a few
#: thousandths of an edge it can stall, and the trial returns the chain to MALA.
_LAPLACE_T_DF = 7.0
_LAPLACE_T_TRIAL = 100
_LAPLACE_T_KEEP = 0.5


class _LaplaceT:
    """A multivariate t independence proposal for ρ: location ``m``, scale Cholesky ``L``."""

    def __init__(self, m, L):
        self.m, self.L = np.asarray(m, dtype=np.float64), L
        self.Linv = np.linalg.inv(L)

    def logq(self, rho) -> float:
        z = self.Linv @ (rho - self.m)
        return -0.5 * (_LAPLACE_T_DF + 3.0) * np.log1p(z @ z / _LAPLACE_T_DF)

    def draw(self, rng) -> np.ndarray:
        z = rng.standard_normal(3)
        return self.m + self.L @ (
            z / np.sqrt(rng.chisquare(_LAPLACE_T_DF) / _LAPLACE_T_DF)
        )


def run_flow_gibbs(
    target: _FlowTarget,
    *,
    draws: int = 1000,
    tune: int = 500,
    step_size: float = 5e-4,
    target_accept: float = 0.57,
    seed: int = 0,
    chain_idx: int = 0,
    progress_manager=None,
):
    """MALA on ``ρ | σ²`` (``β`` integrated out), then ``β``, ``σ²``, for the unrestricted flows.

    Returns a dict of posterior draws of ``rho`` (a column each for ``d, o, w``),
    ``beta`` and ``sigma``, and each draw's Jacobian, ``log_abs_det``.  The MALA
    proposal is preconditioned by a Laplace metric, the inverse negative Hessian of
    the collapsed target, refreshed at a quarter and a half of tuning and frozen
    after; ``step_size`` is the isotropic step before the first refresh.  The step
    size is adapted during tuning toward ``target_accept`` (≈0.57 is optimal for
    MALA).  Proposals are cut to the prior's box (:class:`_BoxNormal`).

    At the half-tuning refresh the chain tries an independence proposal, a t at
    the Laplace (one Newton step from the chain's ρ, the metric as scale), for
    ``_LAPLACE_T_TRIAL`` iterations, and keeps it for the rest of the run if
    its acceptance there reaches ``_LAPLACE_T_KEEP``; otherwise MALA resumes,
    still adapting.  Where the posterior is near-Gaussian the t mixes faster;
    near the stationarity wall it fails the trial.  ``rho_independence`` in the
    result says which the chain kept.  A Laplace centered outside the prior's
    region, or a warmup too short for the trial, keeps MALA.
    """
    rng = np.random.default_rng(seed)
    rho = stable_start(*target.bounds, target.corners)
    beta, sigma2 = target.draw_beta_sigma2(rho, rng, target.sigma2_beta)
    logp, grad = target.logpost_and_grad(rho, sigma2)

    out = {k: [] for k in ("rho", "beta", "sigma", "log_abs_det")}
    log_eps = np.log(step_size)
    metric = np.eye(3)
    steps = _BoxNormal(metric, target.bounds, rho)
    refresh = {tune // 4, tune // 2} - {0}
    # The Laplace t's trial ends inside warmup, or there is none.
    trial_end = tune // 2 + _LAPLACE_T_TRIAL
    has_trial = tune // 2 > 0 and trial_end < tune
    laplace_t, trial_accept, kept_t = None, 0.0, False
    accepted_window = 0
    window = 0
    for it in range(tune + draws):
        current = target.ld  # evaluating a proposal moves it
        accept, accepted = 0.0, False
        if laplace_t is None:
            # --- MALA proposal on ρ | σ², preconditioned by the metric ---
            eps = np.exp(log_eps)
            scale = np.sqrt(2 * eps)
            prop, q_fwd = steps.draw(rho + eps * metric @ grad, scale, rng)
            logp_p, grad_p = target.logpost_and_grad(prop, sigma2)
            if np.isfinite(logp_p):
                q_bwd = steps.logq(rho, prop + eps * metric @ grad_p, scale)
                log_alpha = (logp_p - logp) + (q_bwd - q_fwd)
                accept = min(1.0, np.exp(min(0.0, log_alpha)))
                accepted = np.log(rng.uniform()) < log_alpha
        else:
            # --- independence proposal on ρ | σ², from the Laplace t ---
            prop = laplace_t.draw(rng)
            if target.in_bounds(prop):
                logp_p, grad_p = target.logpost_and_grad(prop, sigma2)
                log_alpha = (logp_p - laplace_t.logq(prop)) - (
                    logp - laplace_t.logq(rho)
                )
                accept = min(1.0, np.exp(min(0.0, log_alpha)))
                accepted = np.log(rng.uniform()) < log_alpha
            if it <= trial_end:
                trial_accept += accept
        if accepted:
            rho, logp, grad = prop, logp_p, grad_p
        else:
            target.ld = current
        # --- step-size and metric adaptation (during tuning, under MALA) ---
        if it < tune and laplace_t is None:
            accepted_window += accept
            window += 1
            if window == 50:
                rate = accepted_window / window
                log_eps += 0.5 * (rate - target_accept)  # nudge toward target
                accepted_window = 0
                window = 0
            if it in refresh:
                laplace = _laplace_metric(target, rho, sigma2)
                if laplace is not None:
                    metric = laplace
                    # The Laplace: one Newton step from ρ, the metric as scale.
                    mode = rho + metric @ grad
                    steps = _BoxNormal(metric, target.bounds, mode)
                    # The metric carries the scale: restart near MALA's optimum.
                    log_eps = np.log(0.5)
                    accepted_window = window = 0
                    if it == tune // 2 and has_trial and target.in_bounds(mode):
                        laplace_t = _LaplaceT(mode, np.linalg.cholesky(metric))
        elif laplace_t is not None and it == trial_end:
            kept_t = trial_accept / _LAPLACE_T_TRIAL >= _LAPLACE_T_KEEP
            if not kept_t:
                laplace_t = None  # MALA resumes, still adapting
        # --- β, σ² given ρ: β first, so (ρ, β) is a blocked draw given σ² ---
        beta, sigma2 = target.draw_beta_sigma2(rho, rng, sigma2)
        logp, grad = target.logpost_cached(rho, sigma2)
        if it >= tune:
            out["rho"].append(rho)
            out["beta"].append(beta)
            out["sigma"].append(np.sqrt(sigma2))
            out["log_abs_det"].append(target.jacobian(rho)[0])
        # --- progress bar ---
        if progress_manager is not None:
            progress_manager.update(chain_idx, it, tuning=it < tune)
    result = {k: np.asarray(v) for k, v in out.items()}
    result["rho_independence"] = kept_t
    return result


def sample_gaussian_flow(
    prefix: str,
    W,
    y,
    X,
    logdet,
    *,
    draws: int = 1000,
    tune: int = 500,
    chains: int = 2,
    step_size: float = 5e-4,
    bounds: tuple[float, float] = (-1.0, 1.0),
    coord_names=None,
    random_seed=None,
    compute_log_likelihood: bool = True,
    progressbar: bool = True,
    n_jobs: int = -1,
    **likelihood,
):
    """Sample the unrestricted SAR (``prefix="rho"``) or SEM (``"lam"``) flow.

    Returns a ``DataTree`` of ``{prefix}_d, {prefix}_o, {prefix}_w, beta, sigma``,
    with every draw's Jacobian in ``sample_stats["log_abs_det"]`` and, with
    ``compute_log_likelihood``, the pointwise log-likelihood, the Jacobian spread
    over it.  That is ``chains × draws × n²T`` numbers.

    ``logdet``, ``bounds`` and ``likelihood`` (``T``, the fixed-effects dimensions
    and the priors) are :class:`_FlowTarget`'s.  Chains run in worker processes
    unless ``n_jobs=1`` (:func:`~.._utils._chains.run_chains`).
    """
    import arviz as az

    from .._utils._chains import run_chains
    from .._utils._seeds import spawn_chain_seeds

    if coord_names is None:
        coord_names = [f"x{j}" for j in range(np.asarray(X).shape[1])]
    target = {"rho": SARFlowTarget, "lam": SEMFlowTarget}[prefix](
        W, y, X, logdet, bounds=bounds, **likelihood
    )

    def _chain_fn(chain_id, seed, progress):
        return run_flow_gibbs(
            target,
            draws=draws,
            tune=tune,
            step_size=step_size,
            seed=seed,
            chain_idx=chain_id,
            progress_manager=progress,
        )

    posts = run_chains(
        _chain_fn,
        spawn_chain_seeds(random_seed, chains),
        draws=draws,
        tune=tune,
        n_jobs=n_jobs,
        progressbar=progressbar,
        model_type="flow",
    )

    out = {k: np.stack([p[k] for p in posts]) for k in posts[0]}
    groups = {
        "posterior": {f"{prefix}_{k}": out["rho"][..., j] for j, k in enumerate("dow")}
        | {"sigma": out["sigma"], "beta": out["beta"]},
        "sample_stats": {"log_abs_det": out["log_abs_det"]},
    }
    if compute_log_likelihood:
        flat = (
            out[k].reshape(chains * draws, *out[k].shape[2:])
            for k in ("rho", "beta", "sigma", "log_abs_det")
        )
        groups["log_likelihood"] = {
            "obs": target.log_likelihood(*flat).reshape(chains, draws, -1)
        }
    idata = az.from_dict(
        groups,
        coords={"coefficient": list(coord_names)},
        dims={"beta": ["coefficient"]},
    )
    # Per chain, 1 where the ρ step kept the Laplace t after its warmup trial.
    idata.attrs["rho_independence"] = out["rho_independence"].astype(int).tolist()
    return idata
