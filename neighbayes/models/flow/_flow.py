"""The flow (origin-destination) model base and the count flow families.

:class:`FlowModel` carries the flow structure every family shares: an
:math:`n \\times n` flow matrix per period (or its vectorized form), periods
stacked time-first, and three Kronecker-product weight matrices

.. math::

    W_d = I_n \\otimes W, \\quad W_o = W \\otimes I_n, \\quad W_w = W \\otimes W,

following :cite:t:`lesage2008SpatialEconometric`, with :math:`N = n^2`
pairs.  The families are in :mod:`._gaussian`, :mod:`._count`, :mod:`._zinb`
and :mod:`._hurdle`.
"""

from __future__ import annotations

import warnings
from abc import abstractmethod
from functools import cached_property
from typing import Optional, Union

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import scipy.sparse as sp

from ..._lazy_deps import pm, xr
from ..._logdet import (
    FLOW_LOGDET_METHODS,
    fit_key,
    logdet_key,
)
from ..._logdet._flow_aaa import FlowAAALogdet
from ...graph import _weights_to_csr, flow_lags
from .._base._panel import _absorbed_columns, _demean_panel
from .._mixins._flow_shared import FlowSharedMethods
from ..base import SpatialModel
from ._effects import EFFECT_KEYS, FlowEffectSums, aspatial_sums, flow_effects


class FlowModel(FlowSharedMethods, SpatialModel):
    """Abstract base class for Bayesian spatial flow regression models.

    Unlike :class:`~neighbayes.models.base.SpatialModel`, this class works
    with an :math:`N = n^2` vectorized response per period and three
    Kronecker-product weight matrices constructed from a single ``n x n``
    graph.  The API mirrors :class:`~neighbayes.models.base.SpatialModel`
    (``fit``, ``summary``, ``inference_data``) but the internals are tailored
    to the flow structure.  A panel stacks ``T`` periods time-first; ``T=1``
    is the cross-section.

    The model accepts a full O-D design matrix *X* of shape ``(N T, p)``,
    typically produced by :func:`~neighbayes.graph.flow_design_matrix`.

    Parameters
    ----------
    y : array-like
        The flows: shape ``(n, n)`` or ``(N,)`` for a cross-section, and
        ``(T, n, n)``, ``(T, N)`` or ``(N T,)`` for a panel.
    X : np.ndarray or pandas.DataFrame, shape (N T, p)
        Full origin-destination design matrix, periods stacked time-first.
        If a DataFrame, column names are inferred automatically.
    W : libpysal.graph.Graph or scipy.sparse / dense (n×n) matrix
        Row-standardized weights on *n* units (Graph or matrix).
        Validated by :func:`~neighbayes.graph._graph_to_csr`.
    T : int, default 1
        Number of periods; ``1`` is the cross-section.
    col_names : list[str], optional
        Column labels for *X*.  If *X* is a DataFrame, column names are
        inferred automatically.  Defaults to ``["x0", "x1", ...]``.
    k : int, optional
        Number of unit attribute columns in the design matrix (i.e.,
        the number of destination/origin variable pairs).  When the design
        matrix follows the standard LeSage layout
        ``[intercept, intra_indicator, dest_*, orig_*, intra_*, (dist)]``,
        *k* can be inferred from the column names.  Provide *k* explicitly
        if column names do not follow the ``dest_*``/``orig_*`` convention.
    priors : dict, optional
        Override default priors.  Supported keys vary by subclass.
    logdet_method : str, optional
        The flow log-determinant; ``None`` (default) auto-selects.  The
        unrestricted classes take ``"aaa"`` (the default: one rational fit
        to ``log|I - mu W|``) or ``"resolvent"`` (a stochastic estimator); the
        separable classes factor it into ``n x n`` terms and take the
        single-``W`` methods; the aspatial classes have none.
    logdet_decomp : {"auto", "chol", "lu"}, default "auto"
        What supplies the exact values the fit interpolates: sparse Cholesky
        for an undirected ``W``, sparse LU for a directed one.
    nonnegative_dependence : bool, default True
        The unrestricted filter's prior is flat over its three parameters
        between the prior's bounds, where the filter is stable.  If True, they
        are nonnegative as well: with a row-standardized ``W`` and no tighter
        bounds, :math:`\\rho_d + \\rho_o + \\rho_w < 1`.
    robust : bool, default False
        Student-t observation errors, on the classes whose NUTS model has them.
    shared_od_covariates : bool, optional
        If ``None`` (default), the destination and origin design blocks are
        compared and symmetry is auto-detected.  Set explicitly to override
        the heuristic — for example, when using
        :func:`~neighbayes.graph.flow_design_matrix` with distinct
        attributes for the origin and destination sides.  Controls the default
        behavior of :meth:`impacts` when ``mode="auto"``.
    effects : int, default 0
        The panel's fixed effects: ``0`` none, ``1`` pair, ``2`` time, ``3``
        both.  A cross-section takes none.
    """

    #: The flow filter: ``"unrestricted"`` (three free ρ, whose log-determinant
    #: is the AAA fit or the resolvent estimator), ``"separable"``
    #: (``ρ_w = -ρ_d ρ_o``, so ``A = L_o ⊗ L_d``) or ``None`` (``A = I``).
    _flow_filter: Optional[str] = None
    #: Prefix of the spatial parameters' posterior names (``rho_d``, ``lam_d``);
    #: ``None`` for an aspatial family.
    _spatial_prefix: Optional[str] = "rho"
    #: Whether the class's NUTS model has Student-t errors (``robust=True``).
    _robust_nuts = False

    def __init__(
        self,
        y: Union[np.ndarray, pd.Series],
        X: Union[np.ndarray, pd.DataFrame],
        W,
        *,
        T: int = 1,
        col_names: Optional[list] = None,
        k: Optional[int] = None,
        priors: Optional[dict] = None,
        logdet_method: Optional[str] = None,
        nonnegative_dependence: bool = True,
        robust: bool = False,
        shared_od_covariates: Optional[bool] = None,
        effects: int = 0,
        logdet_decomp: str = "auto",
    ):
        self.priors = priors or {}
        self.logdet_method = logdet_method
        self.logdet_decomp = logdet_decomp
        self.nonnegative_dependence = nonnegative_dependence
        self.robust = bool(robust)
        if self.robust and not self._robust_nuts:
            raise NotImplementedError(
                f"robust=True is not supported for {type(self).__name__}."
            )
        self.effects = int(effects)
        if self.effects not in (0, 1, 2, 3):
            raise ValueError("effects must be one of {0,1,2,3}.")
        self._is_row_std = True  # W is assumed row-standardized
        self._idata: Optional[xr.DataTree] = None
        self._pymc_model: Optional[pm.Model] = None

        # Validate and extract the n×n weight matrix (Graph or matrix accepted).
        self._W_sparse: sp.csr_matrix = _weights_to_csr(W)
        self._n: int = self._W_sparse.shape[0]
        self._N: int = self._n * self._n

        self._T: int = int(T)
        if self._T <= 0:
            raise ValueError(f"T must be positive, got {T}.")
        if self._T == 1 and self.effects:
            raise ValueError("Fixed effects need a panel (T > 1).")
        self._is_panel = self._T > 1

        self._y_raw = self._flow_vector(y)

        # Validate X and build design matrix
        if isinstance(X, pd.DataFrame):
            if col_names is None:
                col_names = list(X.columns)
            X_arr = X.to_numpy(dtype=np.float64)
        else:
            X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.shape[0] != self._N * self._T:
            raise ValueError(
                f"X must have n^2*T={self._N * self._T} rows, got {X_arr.shape[0]}."
            )
        self._X_raw = X_arr

        if col_names is not None:
            self._feature_names: list[str] = list(col_names)
        elif X_arr.shape[1] == 0:
            self._feature_names = []
        else:
            self._feature_names = [f"x{i}" for i in range(X_arr.shape[1])]

        # Infer k_d and k_o (number of unit attribute columns) for effects computation.
        # Standard LeSage layout: [intercept, intra_indicator, dest_*, orig_*, intra_*, (dist)]
        if k is not None:
            self._k_d = self._k_o = int(k)
        else:
            self._k_d = sum(n.startswith("dest_") for n in self._feature_names)
            self._k_o = sum(n.startswith("orig_") for n in self._feature_names)

        # Locate β_intra slice (Thomas-Agnan & LeSage 2014, §83.4): coefficients
        # on the `intra_*` block contribute to the intraunit shock.  When
        # the design lacks these columns the intra contribution is zero.
        if self._k_d > 0:
            intra_cols = [
                i
                for i, name in enumerate(self._feature_names)
                if name.startswith("intra_")
            ]
            self._intra_idx: Optional[np.ndarray] = (
                np.asarray(intra_cols, dtype=np.int64) if intra_cols else None
            )
        else:
            self._intra_idx = None

        # Detect whether the destination and origin design blocks are
        # identical (the symmetric Xo = Xd case), on the raw design.  When
        # asymmetric the Thomas-Agnan & LeSage (2014, §83.5.2) shortcut of
        # summing dest and orig effects is not appropriate, and
        # `impacts(mode="auto")` falls back to reporting both sides separately.
        if (
            shared_od_covariates is None
            and self._k_d > 0
            and self._k_d == self._k_o
            and X_arr.shape[1] >= 2 + self._k_d + self._k_o
        ):
            dest_block = X_arr[:, 2 : 2 + self._k_d]
            orig_block = X_arr[:, 2 + self._k_d : 2 + self._k_d + self._k_o]
            self._shared_od_covariates: bool = bool(
                np.array_equal(dest_block, orig_block)
            )
        else:
            self._shared_od_covariates = (
                bool(shared_od_covariates)
                if shared_od_covariates is not None
                else (self._k_d == self._k_o)
            )

        # Demean the panel over its N origin-destination pairs.
        self._y, self._X = _demean_panel(
            self._y_raw, self._X_raw, self._N, self._T, self.effects
        )

        # Columns fixed within the demeaning groups (intercept, intra indicator
        # and log distance under pair effects; any time-invariant attribute)
        # are zero after demeaning: absorbed by the fixed effects, not
        # identified.  Drop them from the sampled design, as SpatialModel
        # does; effects read beta in the full layout via _beta_layout, with NaN
        # for absorbed columns.
        self._design_feature_names = list(self._feature_names)
        self._beta_keep: Optional[np.ndarray] = None
        if self.effects != 0:
            absorbed = _absorbed_columns(self._X, X_arr)
            if absorbed.any():
                keep = np.flatnonzero(~absorbed)
                self._beta_keep = keep
                self._X = self._X[:, keep]
                self._feature_names = [self._feature_names[j] for j in keep]
                slopes = [
                    name
                    for name, a in zip(self._design_feature_names, absorbed)
                    if a and name.startswith(("dest_", "orig_", "intra_x"))
                ]
                if slopes:
                    warnings.warn(
                        f"{slopes} do not vary within the fixed-effect groups and "
                        "are absorbed; their effects are not identified (NaN).",
                        UserWarning,
                        stacklevel=2,
                    )

        #: ``n log|I − ρW|``: the separable filter's ``log|L_o ⊗ L_d|`` is this at
        #: ρ_d plus this at ρ_o.
        self._separable_logdet = None
        if self._flow_filter == "unrestricted":
            if self.logdet_method not in (None, "none", *FLOW_LOGDET_METHODS):
                raise ValueError(
                    f"{type(self).__name__} takes logdet_method 'aaa', "
                    f"'resolvent' or None, got {self.logdet_method!r}."
                )
            if self.logdet_method in (None, "aaa"):  # reject an unknown decomposition
                logdet_key("aaa", self.logdet_decomp, W=self._W_sparse)
        elif self._flow_filter == "separable" and self.logdet_method != "none":
            key = logdet_key(self.logdet_method, self.logdet_decomp, W=self._W_sparse)
            self._separable_logdet = fit_key(self._W_sparse, key, T=self._n)

        # Spatial lags of the (demeaned) flows, period by period.
        # Matrix-free: W⊗W alone would hold nnz(W)² entries.
        self._Wd_y, self._Wo_y, self._Ww_y = flow_lags(
            self._W_sparse, self._y, T=self._T
        )

        self._traces = None

    def _flow_vector(self, y) -> np.ndarray:
        """The flows as one time-first vector of length ``N T``."""
        y_arr = np.asarray(y, dtype=np.float64)
        n, N, T = self._n, self._N, self._T
        shapes = {(T, n, n), (T, N), (N * T,)} | ({(n, n)} if T == 1 else set())
        if y_arr.shape not in shapes:
            expected = (
                "(n, n) or (n^2,)" if T == 1 else "(T, n, n), (T, n^2) or (n^2*T,)"
            )
            raise ValueError(
                f"y must have shape {expected} with n={n}, T={T}; got {y_arr.shape}."
            )
        return y_arr.reshape(-1)

    def __repr__(self) -> str:
        panel = f", T={self._T}, effects={self.effects}" if self._is_panel else ""
        separable = ", separable=True" if self._flow_filter == "separable" else ""
        return (
            f"{type(self).__name__}(n={self._n}, N={self._N}{panel}{separable}, "
            f"k={self._X.shape[1]}, features={self._feature_names})"
        )

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_pymc_model(self) -> pm.Model:
        """Construct and return the PyMC model.  Implemented by subclasses."""

    @abstractmethod
    def _compute_impacts_posterior(
        self, draws: Optional[int] = None
    ) -> dict[str, np.ndarray]:
        """Compute posterior impacts.  Implemented by subclasses."""

    # ------------------------------------------------------------------
    # Public API (fit, spatial_diagnostics_decision, etc.) inherited from
    # FlowSharedMethods — see .._mixins._flow_shared
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Fixed-effects likelihood (Lee & Yu 2010; see SpatialModel)
    # ------------------------------------------------------------------
    # The panel units are the N origin-destination pairs.  With time effects
    # and a row-standardized W, each of W_d, W_o, W_w has unit row sums, so
    # the flow filter removes the eigenvalue 1 - ρ_d - ρ_o - ρ_w
    # ((1 - ρ_d)(1 - ρ_o) when separable).

    @property
    def _fe_unit(self) -> bool:
        return self._lee_yu and self.effects in (1, 3)

    @property
    def _fe_time(self) -> bool:
        return self._lee_yu and self.effects in (2, 3)

    @property
    def _flow_jacobian_shift(self) -> float:
        if not self._fe_time or not self._W_row_standardized():
            return 0.0
        return float(self._jacobian_T)

    @property
    def _flow_fe_dims(self) -> dict:
        """Likelihood dimensions for the flow resolvent samplers."""
        return {
            "jacobian_T": self._jacobian_T,
            "n_eff": self._n_effective,
            "jacobian_shift": self._flow_jacobian_shift,
        }

    def _flow_jacobian(self, logdet, one_minus_rowsum, lib):
        """``jacobian_T·log|A|``, less the time-effects term (``lib``: np or pt)."""
        val = self._jacobian_T * logdet
        m = self._flow_jacobian_shift
        if m:
            val = val - m * lib.log(one_minus_rowsum)
        return val

    def _fe_dof_sigma(self, sigma) -> None:
        """Count ``_n_effective`` observations in a Normal over all rows (σ prior)."""
        surplus = int(np.asarray(self._y).shape[0]) - int(self._n_effective)
        if surplus:
            pm.Potential("fe_dof", surplus * pt.log(sigma))

    def _beta_layout(self, posterior) -> np.ndarray:
        """Posterior ``beta`` draws in the full design layout.

        The effects code indexes the design by position (intercept, intra
        indicator, dest, orig, intra blocks).  Columns absorbed by the fixed
        effects were not sampled and come back as NaN.
        """
        beta = posterior["beta"].values.reshape(-1, len(self._feature_names))
        n_mundlak = len(getattr(self, "_mundlak_names", ()))
        if n_mundlak:
            beta = beta[:, : beta.shape[1] - n_mundlak]
        if getattr(self, "_beta_keep", None) is None:
            return beta
        full = np.full((beta.shape[0], len(self._design_feature_names)), np.nan)
        full[:, self._beta_keep] = beta
        return full

    # ------------------------------------------------------------------
    # Public diagnostics
    # ------------------------------------------------------------------

    def impacts(
        self,
        draws: Optional[int] = None,
        return_posterior_samples: bool = False,
        ci: float = 0.95,
        mode: str = "auto",
    ) -> "pd.DataFrame | tuple[pd.DataFrame, dict[str, np.ndarray]]":
        """Summarize posterior origin/destination/intra/network/total effects.

        Wraps :meth:`_compute_impacts_posterior` to produce a tidy
        DataFrame indexed by predictor with posterior means, credible-interval
        bounds, and Bayesian p-values for each effect type (origin,
        destination, intra, network, total).  Following Thomas-Agnan & LeSage
        (2014, §83.5.2), when destination and origin design blocks differ the
        decomposition is reported separately for shocks applied to each side.

        Parameters
        ----------
        draws : int, optional
            Maximum number of posterior draws to use.  Defaults to all.
        return_posterior_samples : bool, default False
            If True, also return the underlying posterior-draw arrays.
        ci : float, default 0.95
            Credible-interval coverage.
        mode : {"auto", "combined", "separate"}, default "auto"
            Controls whether destination- and origin-side effects are summed
            or reported separately.  ``"auto"`` collapses to combined when
            the destination and origin design blocks are identical
            (``self._shared_od_covariates``) and reports both sides otherwise.
            ``"combined"`` always sums; ``"separate"`` always reports both.

        Returns
        -------
        pandas.DataFrame, or (DataFrame, dict)
            Long-format summary indexed by ``(predictor, side, effect)`` where
            ``side`` is one of ``"combined"``, ``"dest"``, ``"orig"``.
        """
        from ...diagnostics.impacts import _compute_bayesian_pvalue

        if self._idata is None:
            raise RuntimeError("Model has not been fit yet.  Call fit() first.")
        if self._k_d == 0:
            raise RuntimeError(
                "Cannot compute impacts: no `dest_*` columns detected "
                "in the design matrix.  Pass `k=` explicitly when constructing "
                "the model."
            )
        if mode not in {"auto", "combined", "separate"}:
            raise ValueError(
                f"mode must be 'auto', 'combined', or 'separate'; got {mode!r}."
            )

        posterior = self._compute_impacts_posterior(draws=draws)

        if mode == "auto":
            effective_mode = "combined" if self._shared_od_covariates else "separate"
        else:
            effective_mode = mode

        if effective_mode == "combined":
            display = [("combined", eff) for eff in EFFECT_KEYS]
        else:
            display = [(side, eff) for side in ("dest", "orig") for eff in EFFECT_KEYS]

        # Predictor names: dest_* and orig_* labels stripped of the prefix, from
        # the full design (absorbed columns included).
        dest_feature_names = [
            name[len("dest_") :]
            for name in self._design_feature_names
            if name.startswith("dest_")
        ][: self._k_d]
        if len(dest_feature_names) != self._k_d:
            dest_feature_names = [f"x{i}" for i in range(self._k_d)]

        orig_feature_names = [
            name[len("orig_") :]
            for name in self._design_feature_names
            if name.startswith("orig_")
        ][: self._k_o]
        if len(orig_feature_names) != self._k_o:
            orig_feature_names = [f"y{i}" for i in range(self._k_o)]

        # For combined mode: when k_d == k_o, combined effects are the sum
        # of dest and orig (same variables), so use dest names.
        # When k_d != k_o, combined effects are concatenated (different variables).
        if self._k_d == self._k_o:
            feature_names = dest_feature_names
        else:
            feature_names = dest_feature_names + orig_feature_names

        alpha = (1.0 - ci) / 2.0
        rows = []
        for side, effect_name in display:
            key = effect_name if side == "combined" else f"{side}_{effect_name}"
            samples = posterior[key]
            means = samples.mean(axis=0)
            lower = np.quantile(samples, alpha, axis=0)
            upper = np.quantile(samples, 1.0 - alpha, axis=0)
            pvals = _compute_bayesian_pvalue(samples)
            if side == "combined":
                fnames = feature_names
            elif side == "dest":
                fnames = dest_feature_names
            else:
                fnames = orig_feature_names
            for j, fname in enumerate(fnames):
                rows.append(
                    {
                        "predictor": fname,
                        "side": side,
                        "effect": effect_name,
                        "mean": float(means[j]),
                        "ci_lower": float(lower[j]),
                        "ci_upper": float(upper[j]),
                        "bayes_pvalue": float(pvals[j]),
                    }
                )

        df = pd.DataFrame(rows).set_index(["predictor", "side", "effect"])
        if return_posterior_samples:
            return df, posterior
        return df

    def _simulate_y_rep(
        self,
        rho_d: float,
        rho_o: float,
        rho_w: float,
        beta: np.ndarray,
        sigma: Optional[float],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw a single posterior-predictive replicate of every period.

        Default Gaussian implementation: :math:`y_{rep,t} = A^{-1}(X_t \\beta
        + \\sigma\\varepsilon_t)` for each period ``t``, with one sparse
        :math:`LU` factorization of :math:`A` reused across periods.
        Subclasses (OLS, SEM and count variants) override this method.
        """
        N, T = self._N, self._T
        rhs = (self._X @ beta).reshape(T, N).T  # (N, T)
        if sigma is not None:
            rhs = rhs + rng.normal(scale=float(sigma), size=(N, T))
        out = self._solve_A(rho_d, rho_o, rho_w, rhs)  # (N, T)
        return out.T.reshape(-1)  # back to time-first stacked vector

    def posterior_predictive(
        self,
        n_draws: Optional[int] = None,
        random_seed: Optional[int] = None,
    ) -> np.ndarray:
        """Draw posterior-predictive samples ``y_rep``.

        For each (subsampled) posterior draw, simulates every period's flows
        from the implied data-generating process (:meth:`_simulate_y_rep`).

        Parameters
        ----------
        n_draws : int, optional
            Number of posterior draws to use.  Defaults to all.
        random_seed : int, optional
            Seed for the posterior-predictive sampler.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_draws, N * T)`` with posterior-predictive
            flows in time-first stacked order.
        """
        if self._idata is None:
            raise RuntimeError("Model has not been fit yet.  Call fit() first.")

        post = self._idata.posterior
        beta_draws = post["beta"].values.reshape(-1, len(self._feature_names))
        sigma_draws = (
            post["sigma"].values.reshape(-1) if "sigma" in post.data_vars else None
        )
        total = beta_draws.shape[0]
        if self._spatial_prefix is None:
            spatial = np.zeros((total, 3))
        else:
            spatial = np.column_stack(
                [
                    post[f"{self._spatial_prefix}_{k}"].values.reshape(-1)
                    for k in ("d", "o", "w")
                ]
            )
        if n_draws is not None:
            total = min(int(n_draws), total)

        rng = np.random.default_rng(random_seed)
        out = np.empty((total, self._N * self._T), dtype=np.float64)
        for g in range(total):
            sigma_g = float(sigma_draws[g]) if sigma_draws is not None else None
            out[g] = self._simulate_y_rep(*spatial[g], beta_draws[g], sigma_g, rng)
        return out

    # ------------------------------------------------------------------
    # Internal effects helpers
    # ------------------------------------------------------------------

    @cached_property
    def _flow_effect_sums(self) -> FlowEffectSums:
        """The sums behind the effects, fit once, when impacts are first computed."""
        return FlowEffectSums(
            self._W_sparse, separable=self._flow_filter == "separable"
        )

    def _flow_effects(self, beta, rho=None, draws: Optional[int] = None) -> dict:
        """LeSage effects of one period's flows, for the first ``draws`` draws.

        ``beta`` is in the full design's layout.  ``rho`` holds the draws of
        ``(ρ_d, ρ_o, ρ_w)``; ``None`` means the mean is ``Xβ``.
        """
        k_d, k_o = self._k_d, self._k_o
        sums = (
            aspatial_sums(self._n)
            if rho is None
            else self._flow_effect_sums(*(r[:draws] for r in rho))
        )
        dest, orig, intra = np.split(beta[:draws, 2:], [k_d, k_d + k_o], axis=1)
        has_intra = self._intra_idx is not None and intra.shape[1] >= k_d
        return flow_effects(sums, dest, orig, intra[:, :k_d] if has_intra else None)

    def _spatial_draws(self, posterior, keys: str = "dow") -> list[np.ndarray]:
        """The flattened draws of the spatial parameters ``keys`` (``d``, ``o``, ``w``)."""
        return [
            np.asarray(
                posterior[f"{self._spatial_prefix}_{k}"].values.reshape(-1),
                dtype=np.float64,
            )
            for k in keys
        ]

    def _require_idata(self):
        if self._idata is None:
            raise RuntimeError("Model has not been fit yet.  Call fit() first.")
        return self._idata.posterior

    def _effects_unrestricted(self, draws: Optional[int] = None) -> dict:
        """LeSage effects under the unrestricted filter."""
        post = self._require_idata()
        return self._flow_effects(
            self._beta_layout(post), self._spatial_draws(post), draws
        )

    def _effects_separable(self, draws: Optional[int] = None) -> dict:
        """LeSage effects under the separable filter."""
        post = self._require_idata()
        d, o = self._spatial_draws(post, "do")
        return self._flow_effects(self._beta_layout(post), (d, o, -d * o), draws)

    def _effects_aspatial(self, draws: Optional[int] = None) -> dict:
        """Closed-form effects of a mean ``X β`` (no ``X``-mediated spillovers)."""
        return self._flow_effects(self._beta_layout(self._require_idata()), None, draws)

    def _unrestricted_bounds(self) -> tuple[float, float]:
        """The interval of each of the unrestricted filter's three parameters."""
        lower, upper = self._rho_bounds()
        return (max(lower, 0.0) if self.nonnegative_dependence else lower), upper

    def _pymc_unrestricted_rho(self) -> tuple:
        """The unrestricted filter's three parameters, flat where it is stable.

        Where that is the whole simplex, they are a Dirichlet's first three
        components, which NUTS samples with no wall.  Otherwise they are Uniforms,
        with a quadratic wall at the edge of the stable region.
        """
        from ...samplers.flow._filters import (
            STABILITY_MARGIN,
            spectrum_corners,
            stable_start,
        )

        names = ("rho_d", "rho_o", "rho_w")
        lower, upper = self._unrestricted_bounds()
        corners = spectrum_corners(self._W_sparse)
        edge = 1.0 - STABILITY_MARGIN
        if lower == 0.0 and upper >= edge and np.allclose(corners[-1], 1.0):
            simplex = pm.Dirichlet("rho_simplex", a=np.ones(4))
            return tuple(pm.Deterministic(k, simplex[i]) for i, k in enumerate(names))
        inside = float(stable_start(lower, upper, corners, interior=True)[0])
        rho = tuple(pm.Uniform(k, lower, upper, initval=inside) for k in names)
        eigenvalues = 1.0 - pt.dot(corners, pt.stack(rho))
        slack = pt.min(eigenvalues) - STABILITY_MARGIN
        pm.Potential("stability", pt.switch(slack > 0.0, 0.0, -1e6 * slack**2))
        return rho

    @cached_property
    def _unrestricted_logdet(self) -> FlowAAALogdet:
        """``log|A(ρ)|`` and its gradient, fit once."""
        return FlowAAALogdet(self._W_sparse, self.logdet_decomp)

    def _logdet_draws(self, posterior) -> np.ndarray:
        """``log|A(ρ)|`` of one period's filter at every draw, chains end to end."""
        if self._flow_filter == "unrestricted":
            draws = zip(*self._spatial_draws(posterior))
            return np.array([self._unrestricted_logdet(*rho)[0] for rho in draws])
        ld = self._separable_logdet
        if ld is None:
            raise RuntimeError(
                "This model was built without a log-determinant. "
                "Initialize with a separable logdet_method (None/auto, "
                "eigenvalue, cheb, aaa, spline, or stochastic)."
            )
        # log|L_o ⊗ L_d| = n log|L_o| + n log|L_d|
        d, o = self._spatial_draws(posterior, "do")
        return ld.values(d) + ld.values(o)

    def _jacobian_unrestricted(self, posterior) -> np.ndarray:
        """Per-draw Jacobian term of the unrestricted filter."""
        d, o, w = self._spatial_draws(posterior)
        return self._flow_jacobian(self._logdet_draws(posterior), 1 - d - o - w, np)

    def _jacobian_separable(self, posterior) -> np.ndarray:
        """Per-draw Jacobian term of the separable filter."""
        d, o = self._spatial_draws(posterior, "do")
        return self._flow_jacobian(self._logdet_draws(posterior), (1 - d) * (1 - o), np)


class _Aspatial:
    """No filter, ``A = I``: the gravity baselines."""

    _flow_filter = None
    _spatial_prefix = None

    def _compute_impacts_posterior(self, draws: Optional[int] = None) -> dict:
        return self._effects_aspatial(draws)

    def _simulate_y_rep(self, rho_d, rho_o, rho_w, beta, sigma, rng) -> np.ndarray:
        """``y_rep = X β + σ ε`` (every period)."""
        Xb = self._X @ beta
        if sigma is None:
            return Xb
        return Xb + rng.normal(scale=float(sigma), size=Xb.shape[0])
