r"""The Gaussian flow families: :class:`OLSFlow`, :class:`SARFlow`, :class:`SEMFlow`.

Each is one class (see :class:`~neighbayes.models._mixins._designs.FlowDesigns`).
For every period :math:`t` of ``T`` (``T=1`` is the cross-section) the
:math:`N = n^2` flows follow

.. math::

    y_t = \rho_d W_d y_t + \rho_o W_o y_t + \rho_w W_w y_t + X_t\beta
        + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2 I_N),

with :math:`W_d = I_n \otimes W`, :math:`W_o = W \otimes I_n` and
:math:`W_w = W \otimes W` (SARFlow); the same filter on the disturbance
(SEMFlow, parameters ``lam_*``); or no filter (OLSFlow).  ``separable=True``
pins :math:`\rho_w = -\rho_d\rho_o`, so the filter factors as
:math:`L_o \otimes L_d` and its log-determinant is
:math:`n\log|L_d| + n\log|L_o|`.  Panel fixed effects follow Lee and Yu (2010)
(see :class:`~neighbayes.models.flow.FlowModel`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..._backends.sampler_helpers import select_backend
from ..._lazy_deps import pm, pt, xr
from ..._sparse_lu import kron_solve_matrix
from ...graph import flow_lags
from .._base._shared import beta_prior_rv
from .._mixins._designs import FlowDesigns
from ._flow import FlowModel, _Aspatial


class _FilteredFlow:
    """What the lag and error flows share: the Gibbs fit and the PyMC model."""

    #: Whether the filter acts on ``Xβ`` too (the error model), not on ``y`` alone.
    _filters_X = False

    def _fit_static(
        self,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        random_seed: Optional[int] = None,
        *,
        sampler: str | None = None,
        backend: str | None = None,
        step_size: float = 5e-4,
        progressbar: bool = True,
        n_jobs: int = -1,
        idata_kwargs: Optional[dict] = None,
        **sample_kwargs,
    ) -> xr.DataTree:
        """Draw samples from the posterior.

        Parameters
        ----------
        sampler : {"gibbs", "nuts", None}, default None
            ``"gibbs"`` (the default) runs MALA with a Laplace metric on the
            spatial parameters given ``σ²``, ``β`` integrated out, then
            conjugate Gibbs for ``β, σ²``; ``"nuts"`` runs PyMC.  ``robust=True``
            takes NUTS.
        backend : str, optional
            The Gibbs sampler runs on ``"numpy"``.  NUTS takes ``"pymc"`` (the
            default), ``"nutpie"``, ``"numpyro"`` or ``"blackjax"``.
        step_size : float
            The Gibbs sampler's first MALA step, adapted during warmup.
        n_jobs : int, default -1
            Parallel workers for the Gibbs path (``-1`` = all CPUs).
        idata_kwargs : dict, optional
            ``{"log_likelihood": True}`` stores the pointwise log-likelihood
            (one value per draw, chain, and flow-period) for ``az.loo``,
            on either sampler.  Off by default, as in PyMC.
        """
        if sampler is None:
            # The Gibbs sampler is Gaussian; Student-t errors need NUTS.
            sampler = "nuts" if self.robust else "gibbs"
        elif sampler == "gibbs" and self.robust:
            raise NotImplementedError(
                "robust=True has no Gibbs sampler for flows; use sampler='nuts'."
            )
        backend = select_backend(sampler, backend, sample_kwargs)
        if sampler == "nuts":
            return FlowModel.fit(
                self,
                draws=draws,
                tune=tune,
                chains=chains,
                random_seed=random_seed,
                progressbar=progressbar,
                idata_kwargs=idata_kwargs,
                backend=backend,
                **sample_kwargs,
            )
        from ...samplers.flow._gaussian import sample_gaussian_flow

        self._resolve_gibbs_backend(backend, jax=False)
        if sample_kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(sample_kwargs)}")
        self._pymc_model = None
        self._idata = sample_gaussian_flow(
            self._spatial_prefix,
            self._W_sparse,
            self._y,
            self._X,
            self._unrestricted_logdet,
            T=self._T,
            bounds=self._unrestricted_bounds(),
            **self._flow_fe_dims,
            **self._flow_gaussian_priors(),
            draws=draws,
            tune=tune,
            chains=chains,
            step_size=step_size,
            coord_names=list(self._feature_names) or None,
            random_seed=random_seed,
            progressbar=progressbar,
            n_jobs=n_jobs,
            compute_log_likelihood=bool(
                (idata_kwargs or {}).get("log_likelihood", False)
            ),
        )
        self._idata = self._store_conditional_log_likelihood(self._idata)
        return self._idata

    def _rho_bounds(self) -> tuple[float, float]:
        """The prior's bounds on each spatial parameter, ρ or λ."""
        edge = 0.999 if self._flow_filter == "separable" else 1.0
        return (
            float(self.priors.get(f"{self._spatial_prefix}_lower", -edge)),
            float(self.priors.get(f"{self._spatial_prefix}_upper", edge)),
        )

    def _build_pymc_model(self) -> pm.Model:
        """``A(ρ) y = X β + ε`` or, filtering ``X`` too, ``A(λ)(y − X β) = ε``.

        Either is a Normal in ``y`` about its own lags, with the change of
        variables carried by ``log|A|`` per period.
        """
        from ..._ops import FlowLogdetOp

        separable = self._flow_filter == "separable"
        if separable and self._separable_logdet is None:
            raise RuntimeError(
                f"{type(self).__name__}(separable=True) requires precomputed logdet "
                "data; initialize with a separable logdet_method (None/auto, "
                "eigenvalue, cheb, aaa, spline, or stochastic)."
            )
        pv = self._flow_gaussian_priors()

        def lags(V):
            return map(pt.as_tensor_variable, flow_lags(self._W_sparse, V, T=self._T))

        with pm.Model(coords=self._model_coords()) as model:
            rho = self._pymc_rho()
            beta = beta_prior_rv(
                "beta", pv["beta_mu"], pv["beta_cov"], dims="coefficient"
            )
            sigma = self._flow_sigma(pv)
            self._fe_dof_sigma(sigma)
            mu = pt.dot(pt.as_tensor_variable(self._X), beta)
            mu = mu + sum(r * Wy for r, Wy in zip(rho, lags(self._y), strict=True))
            if self._filters_X:
                mu = mu - sum(
                    r * pt.dot(WX, beta)
                    for r, WX in zip(rho, lags(self._X), strict=True)
                )
            _observe(self, mu, sigma, self._y)
            if separable:
                logdet = sum(self._separable_logdet.symbolic(r) for r in rho[:2])
            else:
                logdet, _ = FlowLogdetOp(self._unrestricted_logdet)(*rho)
            pm.Potential("jacobian", self._flow_jacobian(logdet, 1 - sum(rho), pt))
        return model

    def _compute_jacobian_log_det(self, posterior) -> np.ndarray:
        rowsum = sum(self._spatial_draws(posterior))
        return self._flow_jacobian(self._logdet_draws(posterior), 1 - rowsum, np)


def _observe(model, mu, sigma, y_t) -> None:
    """The Normal (or, ``robust=True``, fixed-ν Student-t) observation model."""
    if model.robust:
        pm.StudentT("obs", nu=model._nu, mu=mu, sigma=sigma, observed=y_t)
    else:
        pm.Normal("obs", mu=mu, sigma=sigma, observed=y_t)


_COMMON_PARAMS = """
    Parameters
    ----------
    y : array-like
        The flows: ``(n, n)`` or ``(n²,)`` for a cross-section; ``(T, n, n)``,
        ``(T, n²)`` or ``(n² T,)`` for a panel, periods stacked time-first.
    X : np.ndarray or pandas.DataFrame, shape (n² T, p)
        Origin-destination design, typically from
        :func:`~neighbayes.graph.flow_design_matrix`; DataFrame columns are
        kept as feature names. A column of ones is added if it has no constant.
    W : libpysal.graph.Graph or scipy.sparse / dense (n×n) matrix
        Row-standardized weights on *n* units.
    T : int, default 1
        Number of periods; ``1`` is the cross-section.
    pair_effects : {None, "fixed"}, default None
        Fixed origin-destination pair effects (panels only), concentrated out
        by the within transform; columns fixed within pairs are absorbed.
    time_effects : bool, default False
        Fixed period effects (panels only).
    col_names : list of str, optional
        Column labels for ``X``.
    k : int, optional
        Number of destination/origin variable pairs, inferred from
        ``dest_*``/``orig_*`` column names when omitted.
    shared_od_covariates : bool, optional
        Whether the destination and origin design blocks are identical;
        detected when ``None``.  Sets the default ``impacts(mode="auto")``.
    robust : bool, default False
        Student-t errors with ``ν`` fixed at ``priors["nu"]`` (default 4,
        LeSage's ``rval``), sampled by NUTS."""


class _GaussianFlowConditional:
    """The stored pointwise term of a Gaussian flow: each flow given the others."""

    _robust_nuts = True

    def _store_conditional_log_likelihood(self, idata):
        """Store ``log p(y_i | y_-i, theta)``; keep the joint in ``log_joint``.

        The filter is ``I - par_d W_d - par_o W_o - par_w W_w`` with
        ``W_d = I (x) W``, ``W_o = W (x) I`` and ``W_w = W (x) W`` on each period's
        flows (Bürkner, Gabry and Vehtari 2021, Prop. 1; ``_base/_conditional.py``).
        A robust flow with fixed effects has no such form and keeps the stored
        term, with a warning.
        """
        import warnings

        from .._base._conditional import (
            gaussian_conditional_loglik,
            student_t_conditional_loglik,
        )
        from .._base._shared import _write_log_likelihood_to_idata

        if "log_likelihood" not in idata.children:
            return idata
        if self.robust and (self._fe_unit or self._fe_time):
            warnings.warn(
                "A robust flow with fixed effects has no conditional density "
                "p(y_i | y_-i) in closed or one-dimensional form; its stored "
                "log-likelihood is not a leave-one-out term.",
                UserWarning,
                stacklevel=3,
            )
            return idata
        post = idata.posterior
        chains, draws = post.sizes["chain"], post.sizes["draw"]
        S = chains * draws
        sigma = post["sigma"].values.reshape(-1)
        prefix = next((p for p in ("rho", "lam") if f"{p}_d" in post), None)
        if prefix is None:
            par = np.zeros((S, 3))
        else:
            d = post[f"{prefix}_d"].values.reshape(-1)
            o = post[f"{prefix}_o"].values.reshape(-1)
            w = (
                post[f"{prefix}_w"].values.reshape(-1)
                if f"{prefix}_w" in post
                else -d * o
            )
            par = np.column_stack([d, o, w])
        W = sp.csr_matrix(self._W_sparse)
        I_n = sp.identity(self._n, format="csr")
        Ws = [
            sp.kron(I_n, W, format="csr"),
            sp.kron(W, I_n, format="csr"),
            sp.kron(W, W, format="csr"),
        ]
        T, N = self._T, self._N
        X = np.asarray(self._X, dtype=np.float64)
        beta = post["beta"].values.reshape(S, -1)
        if beta.shape[1] != X.shape[1]:
            raise ValueError(
                f"beta has {beta.shape[1]} columns; the design has {X.shape[1]}."
            )

        def filtered(M):
            """``M - sum_k par_k W_k M`` per period, for ``M`` of shape (draws, N*T)."""
            out = M.copy()
            flat = M.reshape(-1, N).T
            for k, Wk in enumerate(Ws):
                lagged = np.asarray(Wk @ flat).T.reshape(M.shape)
                out -= par[:, [k]] * lagged
            return out

        y = np.broadcast_to(np.asarray(self._y, dtype=np.float64), (S, N * T))
        if prefix == "lam":
            e = filtered(y - beta @ X.T)
        else:
            e = filtered(np.array(y)) - beta @ X.T
        stored = idata.log_likelihood["obs"].values
        idata["log_joint"] = xr.Dataset(
            {"obs": (("chain", "draw"), stored.reshape(chains, draws, -1).sum(axis=-1))}
        )
        if self.robust:
            ll = student_t_conditional_loglik(e, par, sigma, self._nu, Ws, T=T)
        else:
            c = 1.0 / T if self._fe_unit else 0.0
            ll = gaussian_conditional_loglik(
                e, par, sigma**2, Ws, T=T, c=c, time_effects=self._fe_time
            )
        _write_log_likelihood_to_idata(idata, ll.reshape(chains, draws, -1))
        return idata


class OLSFlow(_GaussianFlowConditional, FlowDesigns, _Aspatial, FlowModel):
    r"""Non-spatial Bayesian origin-destination gravity model.

    The conventional log-linear gravity specification of
    :cite:t:`thomas-agnan2014SpatialEconometric` (eq. 83.2) with no spatial
    lag terms, :math:`y_t = X_t\beta + \varepsilon_t`, sampled by NUTS.  It
    is the null model of the flow LM tests (``spatial_diagnostics()``).
    """

    __doc__ = (
        __doc__
        + _COMMON_PARAMS
        + """
    priors : dict, optional
        ``beta_mu``, ``beta_sigma`` (default Gelman et al. 2008, scaled to
        ``sd(y)`` and each column's sd), ``sigma2_alpha``, ``sigma2_beta``
        (InverseGamma on ``σ²``, default 2 and ``Var(y)``) and ``nu``.
    """
    )

    _DESIGNS = {"static": {}}

    def _build_pymc_model_static(self) -> pm.Model:
        pv = self._flow_gaussian_priors()
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        y_t = pt.as_tensor_variable(self._y.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            beta = beta_prior_rv(
                "beta", pv["beta_mu"], pv["beta_cov"], dims="coefficient"
            )
            sigma = self._flow_sigma(pv)
            self._fe_dof_sigma(sigma)
            _observe(self, pt.dot(X_t, beta), sigma, y_t)
        return model


class SARFlow(_GaussianFlowConditional, FlowDesigns, _FilteredFlow, FlowModel):
    r"""Bayesian SAR origin-destination flow model.

    .. math::

        y_t = \rho_d W_d y_t + \rho_o W_o y_t + \rho_w W_w y_t + X_t\beta
            + \varepsilon_t

    The unrestricted flow's ``fit()`` runs a Gibbs sampler with a gradient step
    on the spatial parameters; ``sampler="nuts"`` runs PyMC.
    ``separable=True`` pins :math:`\rho_w = -\rho_d\rho_o` and samples by NUTS.
    """

    __doc__ = (
        __doc__
        + _COMMON_PARAMS
        + """
    separable : bool, default False
        Pin ``ρ_w = -ρ_d ρ_o``.
    logdet_method : str, optional
        The unrestricted filter has one, ``"aaa"``: a rational fit to
        ``log|I − μW|`` from 48 sparse factorizations.  The separable filter
        takes the single-``W`` methods (``"eigenvalue"``, ``"cheb"``, ``"aaa"``,
        ``"spline"``, ``"stochastic"``).
    logdet_decomp : {"auto", "chol", "lu"}, default "auto"
        What supplies the exact log-determinant values.
    nonnegative_dependence : bool, default True
        The unrestricted filter's prior is flat over ``ρ_d, ρ_o, ρ_w`` in
        ``[rho_lower, rho_upper]`` where the filter is stable; True also holds
        all three at or above 0.  The separable filter always takes Uniform
        priors on ``ρ_d`` and ``ρ_o``.
    priors : dict, optional
        ``beta_mu``, ``beta_sigma``, ``sigma2_alpha``, ``sigma2_beta`` (as
        :class:`OLSFlow`), ``rho_lower``, ``rho_upper`` (default ±1, ±0.999
        separable), which bound each spatial parameter, and ``nu``.
    """
    )

    _DESIGNS = {
        "static": {"_flow_filter": "unrestricted"},
        "separable": {"_flow_filter": "separable"},
    }

    def _compute_impacts_posterior_static(self, draws: Optional[int] = None) -> dict:
        return self._effects_unrestricted(draws)

    def _compute_impacts_posterior_separable(self, draws: Optional[int] = None) -> dict:
        return self._effects_separable(draws)


class SEMFlow(_GaussianFlowConditional, FlowDesigns, _FilteredFlow, FlowModel):
    r"""Bayesian spatial-error origin-destination flow model.

    .. math::

        y_t = X_t\beta + u_t, \qquad
        u_t = \lambda_d W_d u_t + \lambda_o W_o u_t + \lambda_w W_w u_t
            + \varepsilon_t

    The mean is :math:`X_t\beta`, so the effects are the closed form of
    :class:`OLSFlow` (Thomas-Agnan and LeSage 2014, Table 83.1).  The
    unrestricted flow's ``fit()`` runs a Gibbs sampler with a gradient step on
    the spatial parameters; ``sampler="nuts"`` runs PyMC.  ``separable=True``
    pins :math:`\lambda_w = -\lambda_d\lambda_o` and samples by NUTS.
    """

    __doc__ = (
        __doc__
        + _COMMON_PARAMS
        + """
    separable : bool, default False
        Pin ``λ_w = -λ_d λ_o``.
    logdet_method, logdet_decomp, nonnegative_dependence
        As :class:`SARFlow`, for ``λ``.
    priors : dict, optional
        As :class:`SARFlow`, with ``lam_lower``, ``lam_upper``.
    """
    )

    _DESIGNS = {
        "static": {"_flow_filter": "unrestricted"},
        "separable": {"_flow_filter": "separable"},
    }
    _spatial_prefix = "lam"
    _filters_X = True

    def _compute_impacts_posterior(self, draws: Optional[int] = None) -> dict:
        return self._effects_aspatial(draws)

    def _simulate_y_rep_static(
        self, lam_d, lam_o, lam_w, beta, sigma, rng
    ) -> np.ndarray:
        """``y_rep,t = X_t β + B^{-1} ε_t``."""
        Xb = self._X @ beta
        if sigma is None:
            return Xb
        eps = rng.normal(scale=float(sigma), size=(self._N, self._T))
        return Xb + self._solve_A(lam_d, lam_o, lam_w, eps).T.reshape(-1)

    def _simulate_y_rep_separable(
        self, lam_d, lam_o, lam_w, beta, sigma, rng
    ) -> np.ndarray:
        """``y_rep,t = X_t β + (L_o ⊗ L_d)^{-1} ε_t`` by two ``n × n`` solves."""
        Xb = self._X @ beta
        if sigma is None:
            return Xb
        n = self._n
        I_n = sp.eye(n, format="csr", dtype=np.float64)
        Ld = (I_n - lam_d * self._W_sparse).tocsr()
        Lo = (I_n - lam_o * self._W_sparse).tocsr()
        eps = rng.normal(scale=float(sigma), size=(self._N, self._T))
        return Xb + kron_solve_matrix(Lo, Ld, eps, n).T.reshape(-1)
