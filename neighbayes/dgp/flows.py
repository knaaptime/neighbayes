"""Simulators of origin–destination flows.

``N = n²`` flows between ``n`` units pass through the filter

.. math::

    A = I_N - \\rho_d W_d - \\rho_o W_o - \\rho_w W_w, \\qquad
    W_d = I_n \\otimes W, \\; W_o = W \\otimes I_n, \\; W_w = W \\otimes W,

in a Gaussian (SAR or SEM), Poisson, negative binomial, zero-inflated or hurdle
model.  Each simulator draws one cross-section, or a panel when given ``T``;
``separable=True`` sets :math:`\\rho_w = -\\rho_d \\rho_o` (see ``_design.flow``).
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse.linalg as spla
from libpysal.graph import Graph

from ..graph import _graph_to_csr, flow_design_matrix
from ._design import aspatial, flow, simulator
from .hurdle import _intercept_shift, truncated_negative_binomial
from .utils import (
    _resolve_flow_geometry,
    _time_effects,
    pairwise_distance_matrix,
    resolve_offset,
    spatial_filter_factor,
)

# ---------------------------------------------------------------------------
# Shared parts
# ---------------------------------------------------------------------------


class _FlowFilter:
    """The N×N flow filter ``I_N − r_d W_d − r_o W_o − r_w W_w``, never materialized.

    On the flow array ``Y = v.reshape(n, n)`` (origins × destinations, the
    row-major order of the Kronecker products) the three terms are ``YWᵀ``,
    ``WY`` and ``WYWᵀ``, so the operator costs a few n-sized sparse products
    and ``W⊗W`` — ``nnz(W)²`` entries — is never built.

    Solves are exact for the separable filter ``r_w = −r_d·r_o``, which
    factors as ``(I − r_o W) ⊗ (I − r_d W)``: two n×n SuiteSparse factors
    (see :func:`spatial_filter_factor`), with
    ``Y = B_o⁻¹ R B_d⁻ᵀ``.  Otherwise GMRES on the matrix-free operator,
    preconditioned by that separable solve.

    ``prefix`` names the parameters in messages: ``rho`` or ``lam``.
    """

    def __init__(
        self, G: Graph, r_d: float, r_o: float, r_w: float, prefix: str = "rho"
    ):
        self.W = _graph_to_csr(G)
        self.n = self.W.shape[0]
        self.r_d, self.r_o, self.r_w = float(r_d), float(r_o), float(r_w)
        self.separable = abs(self.r_w + self.r_d * self.r_o) <= 1e-12 * max(
            1.0, abs(self.r_w)
        )
        self._warn_if_unstable(prefix)
        self._singular = (
            f"The flow filter I_N - {prefix}_d*Wd - {prefix}_o*Wo - {prefix}_w*Ww is "
            f"singular. Check that {prefix}_d + {prefix}_o + {prefix}_w < 1 for "
            "row-stochastic W."
        )
        try:
            self._solve_o = spatial_filter_factor(self.W, self.r_o)
            self._solve_d = spatial_filter_factor(self.W, self.r_d)
        except np.linalg.LinAlgError as exc:
            raise ValueError(self._singular) from exc

    def _warn_if_unstable(self, prefix: str) -> None:
        """Warn when a sufficient bound for stability fails, for a W of spectral radius 1."""
        d, o, w = (f"|{prefix}_{side}|" for side in "dow")
        sizes = abs(self.r_d), abs(self.r_o), abs(self.r_w)
        if self.separable:  # each factor is stable on its own
            bound, value = f"max({d}, {o})", max(sizes[:2])
        else:
            bound, value = f"{d}+{o}+{w}", sum(sizes)
        if value >= 1.0:
            warnings.warn(
                f"{bound} = {value:g} >= 1; the flow filter may be singular or "
                f"numerically unstable. {bound} < 1 is sufficient for stability.",
                stacklevel=5,
            )

    def _right_W(self, Y: np.ndarray) -> np.ndarray:
        """``Y Wᵀ`` for dense Y, as ``(W Yᵀ)ᵀ`` so W stays on the sparse side."""
        return (self.W @ Y.T).T

    def matvec(self, v: np.ndarray) -> np.ndarray:
        Y = np.asarray(v, dtype=np.float64).reshape(self.n, self.n)
        WY = self.W @ Y
        out = Y - self.r_d * self._right_W(Y) - self.r_o * WY
        if self.r_w:
            out = out - self.r_w * self._right_W(WY)
        return out.ravel()

    def _separable_solve(self, v: np.ndarray) -> np.ndarray:
        R = np.asarray(v, dtype=np.float64).reshape(self.n, self.n)
        Z = self._solve_o(R)  # B_o⁻¹ R
        return np.ascontiguousarray(self._solve_d(Z.T).T).ravel()  # Z B_d⁻ᵀ

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=np.float64)
        if self.separable:
            return self._separable_solve(rhs)
        N = self.n * self.n
        A = spla.LinearOperator((N, N), matvec=self.matvec, dtype=np.float64)
        M = spla.LinearOperator((N, N), matvec=self._separable_solve, dtype=np.float64)
        x, info = spla.gmres(
            A,
            rhs,
            x0=self._separable_solve(rhs),
            M=M,
            rtol=1e-10,
            atol=0.0,
            restart=10,
            maxiter=100,
        )
        if info != 0:
            raise ValueError(self._singular)
        return x


class _FlowSetting:
    """What every period of a simulated flow shares: units, distances, coefficients."""

    def __init__(self, n, G, gdf, knn_k, beta_d, beta_o, gamma_dist, *, dist=None):
        self.n, self.G, self.gdf = _resolve_flow_geometry(
            n=n, G=G, gdf=gdf, knn_k=knn_k
        )
        self.dist = pairwise_distance_matrix(self.gdf) if dist is None else dist
        self.dist = np.asarray(self.dist, dtype=np.float64)
        self.beta_d, self.beta_o = beta_d, beta_o
        self.gamma_dist = gamma_dist

    def attributes(self, rng, X=None):
        """The destination and origin attributes: drawn, or the columns of ``X``."""
        n, k_d, k_o = self.n, len(self.beta_d), len(self.beta_o)
        if X is None:
            return rng.standard_normal((n, k_d)), rng.standard_normal((n, k_o))
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[1] == k_d + k_o:
            return X[:, :k_d], X[:, k_d:]
        if X.shape[1] == k_d == k_o:
            return X, X
        raise ValueError(
            f"X must have {k_d + k_o} columns (destination, then origin) or, with "
            f"equal counts, {k_d} for both; got {X.shape[1]}."
        )

    def design(self, Xd, Xo, col_names=None, intercept=0.0):
        """The O–D design of one period's attributes, and ``Xβ``.

        The intra-zonal coefficients are zero in every simulator.
        """
        design = flow_design_matrix(Xd, Xo, col_names=col_names, dist=self.dist)
        beta = np.zeros(design.combined.shape[1])
        beta[0] = intercept
        beta[2 : 2 + design.k_d + design.k_o] = np.r_[self.beta_d, self.beta_o]
        beta[-1] = self.gamma_dist
        return design, design.combined @ beta

    def output(self, designs, **truth) -> dict:
        """What every simulator returns: designs, geometry, and the true parameters."""
        truth |= {
            "beta_d": self.beta_d,
            "beta_o": self.beta_o,
            "gamma_dist": self.gamma_dist,
        }
        return {
            "X": np.vstack([d.combined for d in designs]),
            "col_names": designs[0].feature_names,
            "G": self.G,
            "gdf": self.gdf,
            "dist": self.dist,
            "W": _graph_to_csr(self.G),
            **truth,
            "params_true": truth,
        }


def _flow_betas(beta, k: int | None, default_k: int) -> np.ndarray:
    """One side's coefficients: ``beta``, or one value (default 1) on ``k`` attributes."""
    if np.ndim(beta) == 0:
        return np.full(
            default_k if k is None else k, 1.0 if beta is None else float(beta)
        )
    beta = np.asarray(beta, dtype=np.float64).ravel()
    if k is not None and beta.size != k:
        raise ValueError(f"got {beta.size} coefficients for {k} attributes.")
    return beta


# ---------------------------------------------------------------------------
# Gaussian flows
# ---------------------------------------------------------------------------


def _hetero_flow_sd(Xd: np.ndarray, Xo: np.ndarray) -> np.ndarray:
    """``sqrt(1 + ‖x_dest‖² + ‖x_orig‖²)`` for every flow, origins by row."""
    return np.sqrt(
        1.0 + np.sum(Xd**2, axis=1)[None, :] + np.sum(Xo**2, axis=1)[:, None]
    ).ravel()


def _gaussian_flow(
    prefix: str,
    r: tuple[float, float, float],
    *,
    n,
    G,
    gdf,
    knn_k,
    beta_d,
    beta_o,
    gamma_dist,
    alpha,
    sigma,
    X,
    col_names,
    dist,
    err_hetero,
    distribution,
    seed,
    T,
    pair_effect_sd,
    time_effect_sd,
) -> dict:
    """SAR (``prefix="rho"``) or SEM (``"lam"``) flows; see :func:`simulate_sar_flow`."""
    if distribution not in ("lognormal", "normal"):
        raise ValueError(
            f"distribution must be 'lognormal' or 'normal', got {distribution!r}."
        )
    rng = np.random.default_rng(seed)
    setting = _FlowSetting(
        n, G, gdf, knn_k, _flow_betas(beta_d, None, 1),
        _flow_betas(beta_o, None, 1), gamma_dist,
        dist=dist,
    )  # fmt: skip
    n, N = setting.n, setting.n**2
    A = _FlowFilter(setting.G, *r, prefix=prefix)

    pair = pair_effect_sd * rng.standard_normal(N) if pair_effect_sd > 0 else 0.0
    tau = _time_effects(rng, T or 1, time_effect_sd)
    designs, etas = [], []
    for t in range(T or 1):
        Xd, Xo = setting.attributes(rng, X)
        design, Xbeta = setting.design(Xd, Xo, col_names, intercept=alpha)
        mean = Xbeta + pair + tau[t]
        eps = sigma * rng.standard_normal(N)
        if err_hetero:
            eps *= _hetero_flow_sd(Xd, Xo)
        etas.append(mean + A.solve(eps) if prefix == "lam" else A.solve(mean + eps))
        designs.append(design)

    eta = np.concatenate(etas)
    y = np.exp(eta) if distribution == "lognormal" else eta
    out = setting.output(
        designs,
        **{f"{prefix}_{side}": value for side, value in zip("dow", r)},
        sigma=sigma,
        pair_effect_sd=pair_effect_sd,
        distribution=distribution,
    )
    if T is not None:
        return {**out, "y": y, "eta": eta}
    return {
        **out,
        "y_vec": y,
        "y_mat": y.reshape(n, n),
        "eta_vec": eta,
        "eta_mat": eta.reshape(n, n),
        "X_regional": Xd,
        "X_regional_d": Xd,
        "X_regional_o": Xo,
        "design": design,
    }


@simulator(flow)
def simulate_sar_flow(
    n: int | None = None,
    G: Graph | None = None,
    rho_d: float = 0.3,
    rho_o: float = 0.2,
    rho_w: float = 0.1,
    beta_d: np.ndarray | list | None = None,
    beta_o: np.ndarray | list | None = None,
    sigma: float = 1.0,
    X: np.ndarray | None = None,
    col_names: list | None = None,
    dist: np.ndarray | None = None,
    gamma_dist: float = -0.5,
    alpha: float = 0.0,
    seed: int | None = None,
    gdf=None,
    err_hetero: bool = False,
    knn_k: int = 4,
    distribution: str = "lognormal",
    *,
    T: int | None = None,
    pair_effect_sd: float = 0.0,
    time_effect_sd: float = 0.0,
) -> dict:
    r"""Simulate Gaussian flows with SAR dependence.

    .. math::

        \eta_t = A^{-1}(X_t\beta + c + \tau_t + \varepsilon_t), \quad
        A = I_N - \rho_d W_d - \rho_o W_o - \rho_w W_w, \quad
        \varepsilon_t \sim \mathcal{N}(0, \sigma^2 I_N)

    The observed flows are :math:`y = \exp(\eta)`, or :math:`y = \eta` with
    ``distribution="normal"``.  :class:`~neighbayes.models.SARFlow` fits
    :math:`\eta`, so fit it to ``np.log`` of lognormal flows.

    Pass ``T`` for a panel, with fresh attributes each period; ``pair_effects``
    and ``time_effects`` add the origin–destination pair effects ``c`` and the
    period effects ``τ_t`` (``τ_0 = 0``).

    Parameters
    ----------
    n : int, optional
        Number of spatial units.  Must match *G* or *gdf* when either is given;
        25 without them.
    G : libpysal.graph.Graph, optional
        Spatial graph on the units, row-standardized on entry.  By default, the
        *knn_k* nearest neighbors of *gdf*.
    rho_d, rho_o, rho_w : float
        Destination, origin and network autoregressive parameters.  With
        ``separable=True``, leave ``rho_w`` out: it is ``-rho_d * rho_o``.
    beta_d, beta_o : array-like, optional
        Destination and origin coefficients, one per attribute; they may differ
        in length.  Default ``[1.0]``.
    sigma : float, default 1.0
        Standard deviation of the disturbance.
    X : np.ndarray, shape (n, k_d + k_o) or (n, k), optional
        Destination attributes then origin attributes or, when both sides have
        ``k``, one set for both; a panel repeats them every period.  Drawn from
        N(0, 1) by default.
    col_names : list[str], optional
        Names of the destination attributes.
    dist : np.ndarray, shape (n, n), optional
        Distance or cost matrix, entered as ``log(1 + dist)``.  By default, the
        distances between the points of *gdf*.
    gamma_dist : float, default -0.5
        Coefficient on log distance.
    alpha : float, default 0.0
        Intercept.
    seed : int, optional
        Random seed.
    gdf : geopandas.GeoDataFrame, optional
        The units' geometry.  Default: a synthetic point grid.
    err_hetero : bool, default False
        Scale each flow's disturbance by
        :math:`\sqrt{1 + \|x_d\|^2 + \|x_o\|^2}`.
    knn_k : int, default 4
        Neighbors per unit when the graph is built from *gdf*.
    distribution : {"lognormal", "normal"}, default "lognormal"
        The observed flows' scale.

    Returns
    -------
    dict
        ``X`` (the O–D design matrix), ``col_names``, ``W``, ``G``, ``gdf``,
        ``dist``, and the true parameters, also collected in ``params_true``.

        A cross-section adds ``y_vec``, ``y_mat``, ``eta_vec``, ``eta_mat``, the
        ``design`` (:class:`~neighbayes.graph.FlowDesignMatrix`), and the
        regional attributes ``X_regional_d`` (also ``X_regional``) and
        ``X_regional_o``.  A panel adds ``y`` and ``eta``, stacked by period.

    Raises
    ------
    ValueError
        If the filter is singular.
    """
    return _gaussian_flow(
        "rho", (rho_d, rho_o, rho_w), n=n, G=G, gdf=gdf, knn_k=knn_k, beta_d=beta_d,
        beta_o=beta_o, gamma_dist=gamma_dist, alpha=alpha, sigma=sigma, X=X,
        col_names=col_names, dist=dist, err_hetero=err_hetero,
        distribution=distribution, seed=seed, T=T, pair_effect_sd=pair_effect_sd,
        time_effect_sd=time_effect_sd,
    )  # fmt: skip


@simulator(flow)
def simulate_sem_flow(
    n: int | None = None,
    G: Graph | None = None,
    lam_d: float = 0.3,
    lam_o: float = 0.2,
    lam_w: float = 0.1,
    beta_d: np.ndarray | list | None = None,
    beta_o: np.ndarray | list | None = None,
    sigma: float = 1.0,
    X: np.ndarray | None = None,
    col_names: list | None = None,
    dist: np.ndarray | None = None,
    gamma_dist: float = -0.5,
    alpha: float = 0.0,
    seed: int | None = None,
    gdf=None,
    err_hetero: bool = False,
    knn_k: int = 4,
    distribution: str = "lognormal",
    *,
    T: int | None = None,
    pair_effect_sd: float = 0.0,
    time_effect_sd: float = 0.0,
) -> dict:
    r"""Simulate Gaussian flows with spatially autoregressive disturbances.

    .. math::

        \eta_t = X_t\beta + c + \tau_t + B^{-1}\varepsilon_t, \quad
        B = I_N - \lambda_d W_d - \lambda_o W_o - \lambda_w W_w, \quad
        \varepsilon_t \sim \mathcal{N}(0, \sigma^2 I_N)

    The data of :class:`~neighbayes.models.SEMFlow`.  Arguments and returned
    entries are those of :func:`simulate_sar_flow`, with ``lam_`` for ``rho_``.
    """
    return _gaussian_flow(
        "lam", (lam_d, lam_o, lam_w), n=n, G=G, gdf=gdf, knn_k=knn_k, beta_d=beta_d,
        beta_o=beta_o, gamma_dist=gamma_dist, alpha=alpha, sigma=sigma, X=X,
        col_names=col_names, dist=dist, err_hetero=err_hetero,
        distribution=distribution, seed=seed, T=T, pair_effect_sd=pair_effect_sd,
        time_effect_sd=time_effect_sd,
    )  # fmt: skip


@aspatial(simulate_sar_flow, {"rho_d": 0.0, "rho_o": 0.0, "rho_w": 0.0})
def simulate_ols_flow():
    """Simulate an aspatial Gaussian flow model: :func:`simulate_sar_flow` with every ρ at 0."""


# ---------------------------------------------------------------------------
# Count flows
# ---------------------------------------------------------------------------


@simulator(flow)
def simulate_sar_negbin_flow(
    n: int | None = None,
    k: int = 2,
    k_d: int | None = None,
    k_o: int | None = None,
    rho_d: float = 0.3,
    rho_o: float = 0.2,
    rho_w: float = 0.1,
    beta_d: float | list[float] | None = None,
    beta_o: float | list[float] | None = None,
    alpha: float = 2.0,
    gamma_dist: float = -0.5,
    seed: int = 42,
    G: Graph | None = None,
    err_hetero: bool = False,
    gdf: object = None,
    knn_k: int = 4,
    origin_effect_sd: float | None = None,
    destination_effect_sd: float | None = None,
    offset: np.ndarray | None = None,
    *,
    T: int | None = None,
    pair_effect_sd: float = 0.0,
    time_effect_sd: float = 0.0,
    fe_x_corr: float = 0.0,
) -> dict:
    r"""Simulate negative binomial flow counts with SAR dependence.

    .. math::

        \eta_t = A^{-1}(X_t\beta + c) + \gamma_o + \kappa_d + \tau_t, \qquad
        y_t \sim \operatorname{NegBin}(\mu = \exp(\eta_t + \text{offset}_t),\, \alpha)

    with :math:`\operatorname{Var}(y) = \mu + \mu^2/\alpha` and
    :math:`A = I_N - \rho_d W_d - \rho_o W_o - \rho_w W_w`: the data of
    :class:`~neighbayes.models.SARNegBinFlow`.  Origin levels ``γ``, destination
    levels ``κ`` and period effects ``τ_t`` (``τ_0 = 0``) enter after the filter,
    pair effects ``c`` inside it.

    Pass ``T`` for a panel, with fresh attributes each period; ``pair_effects``
    and ``time_effects`` add ``c`` and ``τ``.

    Parameters
    ----------
    n : int, optional
        Number of spatial units.  Must match *G* or *gdf* when either is given;
        25 without them.
    k : int, default 2
        Attributes per side, where neither a count nor coefficients are given.
    k_d, k_o : int, optional
        Destination and origin attributes.
    rho_d, rho_o, rho_w : float
        Destination, origin and network autoregressive parameters.  With
        ``separable=True``, leave ``rho_w`` out: it is ``-rho_d * rho_o``.
    beta_d, beta_o : float or list of float, optional
        Destination and origin coefficients: one per attribute, or one value for
        all of them.  Default: ones.
    alpha : float, default 2.0
        Dispersion, positive; larger is closer to Poisson.
    gamma_dist : float, default -0.5
        Coefficient on log distance.
    seed : int, default 42
        Random seed.
    G : libpysal.graph.Graph, optional
        Spatial graph on the units, row-standardized on entry.  By default, the
        *knn_k* nearest neighbors of *gdf*.
    err_hetero : bool, default False
        Ignored: the mean and ``alpha`` set the variance.
    gdf : geopandas.GeoDataFrame, optional
        The units' geometry.  Default: a synthetic point grid.
    knn_k : int, default 4
        Neighbors per unit when the graph is built from *gdf*.
    origin_effect_sd, destination_effect_sd : float, optional
        Standard deviations of ``γ`` and ``κ``, the levels of
        ``origin_effects="random"`` and ``destination_effects="random"``.
    offset : np.ndarray, optional
        Log exposure, such as the log of origin times destination population:
        ``n²`` values, or ``n² T`` stacked by period.
    fe_x_corr : float, default 0.0
        Correlation, in ``[0, 1)``, between a panel's pair effects and the first
        destination and origin attributes: each attribute gets a persistent
        component of this weight, and ``c`` loads on those of its origin and
        destination.  It biases a pooled fit.

    Returns
    -------
    dict
        ``X`` (the O–D design matrix), ``col_names``, ``W``, ``G``, ``gdf``,
        ``dist``, and the true parameters, also collected in ``params_true``;
        ``offset``, ``origin_effect`` and ``destination_effect`` when given.

        A cross-section adds the counts ``y_vec`` and ``y_mat``, ``eta_vec``
        (without the offset), the means ``lambda_vec``, the ``design``
        (:class:`~neighbayes.graph.FlowDesignMatrix`), and the regional
        attributes ``Xd`` and ``Xo``.  A panel adds ``y`` and ``lambda``, stacked
        by period, ``pair_effect`` and ``time_effect``.

    Raises
    ------
    ValueError
        If ``alpha <= 0`` or the filter is singular.
    """
    if alpha <= 0:
        raise ValueError("alpha must be strictly positive.")
    if not 0.0 <= fe_x_corr < 1.0:
        raise ValueError("fe_x_corr must lie in [0, 1).")
    if fe_x_corr and T is None:
        raise ValueError("fe_x_corr needs a panel's pair effects (pass T).")
    rng = np.random.default_rng(seed)
    setting = _FlowSetting(
        n, G, gdf, knn_k, _flow_betas(beta_d, k_d, k), _flow_betas(beta_o, k_o, k),
        gamma_dist,
    )  # fmt: skip
    n, N, periods = setting.n, setting.n**2, T or 1
    A = _FlowFilter(setting.G, rho_d, rho_o, rho_w)
    off = resolve_offset(offset, N * periods).reshape(periods, N)

    # Effects draw nothing when off, so the other draws at a seed stay the same.
    pair = np.zeros(N)
    keep = np.sqrt(1.0 - fe_x_corr**2)
    if fe_x_corr > 0.0:
        lasting_d, lasting_o = setting.attributes(rng)
    if pair_effect_sd > 0.0:
        c = rng.standard_normal((n, n))
        if fe_x_corr > 0.0:
            common = (lasting_o[:, :1] + lasting_d[:, :1].T) / np.sqrt(2.0)
            c = fe_x_corr * common + keep * c
        pair = pair_effect_sd * c.ravel()
    tau = _time_effects(rng, periods, time_effect_sd)

    levels, level = {}, 0.0
    designs, etas, mus, ys = [], [], [], []
    for t in range(periods):
        Xd, Xo = setting.attributes(rng)
        if fe_x_corr > 0.0:
            Xd = fe_x_corr * lasting_d + keep * Xd
            Xo = fe_x_corr * lasting_o + keep * Xo
        design, Xbeta = setting.design(Xd, Xo)
        if t == 0:
            if origin_effect_sd is not None:
                levels["origin_effect"] = origin_effect_sd * rng.standard_normal(n)
                level = level + np.repeat(levels["origin_effect"], n)
            if destination_effect_sd is not None:
                levels["destination_effect"] = (
                    destination_effect_sd * rng.standard_normal(n)
                )
                level = level + np.tile(levels["destination_effect"], n)
        eta = A.solve(Xbeta + pair) + level + tau[t]
        mu = np.exp(eta + off[t])
        ys.append(rng.negative_binomial(alpha, alpha / (alpha + mu)).astype(np.int64))
        etas.append(eta)
        mus.append(mu)
        designs.append(design)

    y, eta, mu = (np.concatenate(v) for v in (ys, etas, mus))
    out = {
        **setting.output(
            designs, rho_d=rho_d, rho_o=rho_o, rho_w=rho_w, alpha=float(alpha)
        ),
        **levels,
        **({} if offset is None else {"offset": off.ravel()}),
    }
    if T is not None:
        return {**out, "y": y, "lambda": mu, "pair_effect": pair, "time_effect": tau}
    return {
        **out,
        "y_vec": y,
        "y_mat": y.reshape(n, n),
        "eta_vec": eta,
        "lambda_vec": mu,
        "Xd": Xd,
        "Xo": Xo,
        "design": design,
    }


_negbin_flow = simulate_sar_negbin_flow.__wrapped__  # without the design dispatch


@aspatial(simulate_sar_negbin_flow, {"rho_d": 0.0, "rho_o": 0.0, "rho_w": 0.0})
def simulate_negbin_flow():
    """Simulate an aspatial NB flow model: :func:`simulate_sar_negbin_flow` with every ρ at 0."""


@simulator(flow)
def simulate_sar_poisson_flow(
    n: int | None = None,
    rho_d: float = 0.3,
    rho_o: float = 0.2,
    rho_w: float = 0.1,
    mean_count: float = 8.0,
    signal: float = 0.3,
    seed: int = 42,
    **kwargs,
) -> dict:
    r"""Simulate Poisson flow counts with SAR dependence.

    .. math::

        y_{ij} \sim \operatorname{Poisson}(\mu_{ij}), \qquad
        \log \boldsymbol{\mu} = A(\rho_d, \rho_o, \rho_w)^{-1} X\beta

    Parameters
    ----------
    n : int, optional
        Number of spatial units (``N = n^2`` flows).
    rho_d, rho_o, rho_w : float
        Destination, origin and network autoregressive parameters.  With
        ``separable=True``, leave ``rho_w`` out: it is ``-rho_d * rho_o``.
    mean_count : float, default 8.0
        Mean of the counts' means.  It moves the intercept only: with
        row-standardized weights ``A⁻¹`` maps constants to constants.
    signal : float, default 0.3
        Size of the default coefficients, which sets the spread of ``eta``.  The
        default gives ``sd(eta) ~ 1`` and roughly 5-10% zeros; ``signal=0.9``
        gives ``sd(eta) ~ 3``, 40-50% zeros and counts in the hundreds.  A low
        ``mean_count`` on a small ``n`` leaves a wide posterior for ρ.
    seed : int, default 42
        Random seed.
    **kwargs
        Forwarded to :func:`simulate_sar_negbin_flow`.

    Returns
    -------
    dict
        As :func:`simulate_sar_negbin_flow`, without ``alpha``.
    """
    kwargs = {
        "beta_d": [signal, signal],
        "beta_o": [signal, signal],
        "gamma_dist": -signal,
        **kwargs,
    }
    out = _negbin_flow(
        n=n, rho_d=rho_d, rho_o=rho_o, rho_w=rho_w, alpha=2.0, seed=seed, **kwargs
    )
    del out["alpha"], out["params_true"]["alpha"]
    off = out.get("offset", 0.0)
    eta = out["eta_vec"]
    eta = eta + (np.log(mean_count) - np.log(np.exp(eta + off).mean()))
    mu = np.exp(eta + off)
    y = np.random.default_rng(seed).poisson(mu).astype(np.int64)
    out.update(eta_vec=eta, lambda_vec=mu, y_vec=y, y_mat=y.reshape(out["y_mat"].shape))
    return out


# ---------------------------------------------------------------------------
# Zero-inflated and hurdle flows
# ---------------------------------------------------------------------------


def _default_zero_beta(name: str) -> float:
    """The zero part's default coefficient on the design column ``name``."""
    if name == "intercept":
        return 0.5
    if "distance" in name:
        return -0.5
    return 0.4 if name.startswith(("dest_", "orig_")) else 0.0


def _flow_zero_part(out, rho_d, rho_o, beta, target_pi, pair=0.0, tau=0.0):
    """The zero part's log odds of a nonzero, ``A⁻¹(Xβ + pair) + tau``, and ``β``.

    ``target_pi`` shifts the intercept, inside the filter, until the mean
    probability of a nonzero is ``target_pi``.
    """
    X, names = out["X"], out["col_names"]
    A = _FlowFilter(out["G"], rho_d, rho_o, -rho_d * rho_o)

    def solve(v):
        return np.concatenate([A.solve(b) for b in v.reshape(-1, A.n**2)])

    if beta is None:
        beta = [_default_zero_beta(name) for name in names]
    beta = np.array(beta, dtype=float)
    eta = solve((X @ beta).reshape(-1, A.n**2) + pair) + tau
    if target_pi is not None:
        ones = solve(X[:, 0])
        shift = _intercept_shift(eta, ones, float(target_pi))
        eta = eta + shift * ones
        beta[0] += shift
    return eta, beta


def _with_zero_part(out, T, y, d, eta, **zero_truth):
    """``out`` with the counts ``y`` and the zero part that drew ``d``."""
    out["params_true"].update(zero_truth)
    out.update(zero_truth, y=y, d=d, eta_zero=eta)
    if T == 1:
        out["y_vec"] = y
    return out


@simulator(flow)
def simulate_sar_zinb_flow(
    n: int | None = None,
    rho_d: float = 0.3,
    rho_o: float = 0.2,
    rho_d_zero: float = 0.2,
    rho_o_zero: float = 0.1,
    beta_zero: np.ndarray | None = None,
    target_pi: float | None = None,
    seed: int = 42,
    *,
    T: int = 1,
    **kwargs,
) -> dict:
    r"""Simulate zero-inflated negative binomial flows with SAR dependence.

    The counts are those of :func:`simulate_sar_negbin_flow`; a zero part on the
    same design ``X`` sets some of them to zero:

    .. math::

        \eta_{z,t} = (L_{z,o} \otimes L_{z,d})^{-1} X_t\beta_z,
        \qquad d \sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\eta_z)),
        \qquad y = d \cdot y_{\mathrm{NB}},

    with :math:`L_{z,k} = I_n - \rho_{z,k} W`: the data of
    :class:`~neighbayes.models.SARZINBFlow`, which is implemented as the
    separable flow only, so pass ``separable=True``.

    Parameters
    ----------
    rho_d_zero, rho_o_zero : float
        The zero part's destination and origin dependence.
    beta_zero : array-like, optional
        Zero-part coefficients on the columns of ``X``.  Default: 0.5 on the
        intercept, −0.5 on log distance, 0.4 on the destination and origin
        attributes, 0 elsewhere.
    target_pi : float, optional
        Shift the zero part's intercept so the mean of ``P(d = 1)`` is
        ``target_pi``.
    n, rho_d, rho_o, seed, **kwargs
        As for :func:`simulate_sar_negbin_flow`, whose panel arguments apply too.

    Returns
    -------
    dict
        The entries of a :func:`simulate_sar_negbin_flow` panel (``y_vec`` too in
        a cross-section), with ``d``, ``eta_zero``, ``beta_zero``, ``rho_d_zero``
        and ``rho_o_zero``.
    """
    out = _negbin_flow(
        n=n, rho_d=rho_d, rho_o=rho_o, rho_w=-rho_d * rho_o, T=T, seed=seed, **kwargs
    )
    eta, beta_zero = _flow_zero_part(out, rho_d_zero, rho_o_zero, beta_zero, target_pi)
    rng = np.random.default_rng(seed + 7919)
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta)))
    return _with_zero_part(
        out, T, out["y"] * d, d, eta,
        beta_zero=beta_zero, rho_d_zero=rho_d_zero, rho_o_zero=rho_o_zero,
    )  # fmt: skip


@simulator(flow)
def simulate_sar_hurdle_negbin_flow(
    n: int | None = None,
    rho_d: float = 0.3,
    rho_o: float = 0.2,
    rho_d_zero: float = 0.2,
    rho_o_zero: float = 0.1,
    beta_zero: np.ndarray | None = None,
    target_pi: float | None = None,
    pair_effect_sd_zero: float = 0.0,
    time_effect_sd_zero: float = 0.0,
    seed: int = 42,
    *,
    T: int = 1,
    **kwargs,
) -> dict:
    r"""Simulate hurdle negative binomial flows with SAR dependence.

    The positive counts follow :func:`simulate_sar_negbin_flow` truncated at
    zero; a zero part on the same design ``X`` decides which flows are positive:

    .. math::

        \eta_{z,t} = (L_{z,o} \otimes L_{z,d})^{-1} (X_t\beta_z + c_z)
        + \tau_{z,t},
        \qquad d \sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\eta_z)),
        \qquad y = d \cdot \mathrm{tNB}(\mu, \alpha).

    The data of :class:`~neighbayes.models.SARHurdleNegBinFlow`, which is
    implemented as the separable flow only, so pass ``separable=True``.

    Parameters
    ----------
    rho_d_zero, rho_o_zero, beta_zero, target_pi
        As for :func:`simulate_sar_zinb_flow`.
    pair_effect_sd_zero, time_effect_sd_zero : float, default 0.0
        Standard deviations of the zero part's pair effects ``c_z`` and period
        effects ``τ_z`` (``τ_{z,0} = 0``).
    n, rho_d, rho_o, seed, **kwargs
        As for :func:`simulate_sar_negbin_flow`, whose panel arguments apply too.

    Returns
    -------
    dict
        As :func:`simulate_sar_zinb_flow`, with ``pair_effect_zero`` and
        ``time_effect_zero``.
    """
    out = _negbin_flow(
        n=n, rho_d=rho_d, rho_o=rho_o, rho_w=-rho_d * rho_o, T=T, seed=seed, **kwargs
    )
    N = out["y"].size // T
    rng = np.random.default_rng(seed + 7919)
    pair = pair_effect_sd_zero * rng.standard_normal(N)
    tau = np.zeros(T)
    tau[1:] = time_effect_sd_zero * rng.standard_normal(T - 1)
    eta, beta_zero = _flow_zero_part(
        out, rho_d_zero, rho_o_zero, beta_zero, target_pi, pair, np.repeat(tau, N)
    )
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta)))
    y, positive = np.zeros(d.size, dtype=np.int64), d == 1
    y[positive] = truncated_negative_binomial(
        rng, out["lambda"][positive], out["alpha"]
    )
    return _with_zero_part(
        out, T, y, d, eta,
        beta_zero=beta_zero, rho_d_zero=rho_d_zero, rho_o_zero=rho_o_zero,
        pair_effect_zero=pair, time_effect_zero=tau,
    )  # fmt: skip
