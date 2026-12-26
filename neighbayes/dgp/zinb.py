"""Zero-inflated spatial DGP functions."""

from __future__ import annotations

import numpy as np

from ._design import aspatial, count, simulator
from .cross_sectional import (
    _attach_optional_gdf,
    _check_rho_stability,
)
from .utils import (
    ensure_rng,
    make_design_matrix,
    resolve_offset,
    resolve_weights,
    spatial_filter_factor,
)


@simulator(count)
def simulate_sar_zinb(
    n_side: int | None = None,
    W=None,
    gdf=None,
    rho: float = 0.5,
    rho_zero: float = 0.3,
    beta: np.ndarray | None = None,
    beta_zero: np.ndarray | None = None,
    alpha: float = 2.0,
    X_zero: np.ndarray | None = None,
    X: np.ndarray | None = None,
    W_zero=None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    contiguity: str = "queen",
    target_pi: float | None = None,
    err_hetero: bool = False,
    create_gdf: bool = False,
    geometry_type: str = "polygon",
    offset: np.ndarray | None = None,
) -> dict:
    r"""Simulate the latent zero-inflated SAR negative binomial :class:`SARZINB` fits.

    Each part propagates its own disturbance.  A unit is active, :math:`d_i =
    \mathbf 1(u_i > 0)`, where

    .. math::

        u = (I - \rho_z W_z)^{-1}(X_z\beta_z + \varepsilon_z), \qquad
        \varepsilon_{z,i} \sim \mathrm{Logistic}(0, 1),

    and an active unit's count is :math:`y_i \sim \mathrm{Poisson}(e^{\eta_i})`,

    .. math::

        \eta = (I - \rho W)^{-1}(X\beta + \varepsilon), \qquad
        \varepsilon_i = \log\gamma_i, \;
        \gamma_i \sim \mathrm{Gamma}(\alpha, \alpha);

    an inactive unit's is zero.  With ``T`` (and ``N``) it draws the panel, or
    with ``latent=False`` the panel's reduced form.

    Parameters
    ----------
    n_side : int, optional
        Side length of the square rook grid used when neither ``W`` nor
        ``gdf`` is supplied (``n_side**2`` observations).
    W : Graph or scipy.sparse matrix, optional
        Spatial weights for the count part. Also used for the zero part
        when ``W_zero`` is not provided.
    gdf : GeoDataFrame, optional
        Geodataframe used to construct weights.
    rho : float, default 0.5
        Spatial autoregressive parameter for the count part.
    rho_zero : float, default 0.3
        Spatial autoregressive parameter for the zero part.
    beta : ndarray, optional
        Count-part coefficients (including intercept). Defaults to
        ``[1.0, 0.6]``.
    beta_zero : ndarray, optional
        Zero-part coefficients (including intercept). Defaults to
        ``[0.3, 1.0]``.
    alpha : float, default 2.0
        NB2 dispersion parameter. Must be strictly positive.
    X_zero : ndarray, optional
        Zero-part covariate matrix of shape ``(nobs, p)``. If not provided,
        a random design matrix is generated from ``beta_zero``.
    X : ndarray, optional
        Count covariate matrix of shape ``(nobs, k)``. If not provided,
        a random design matrix is generated from ``beta``.
    W_zero : Graph or scipy.sparse matrix, optional
        Spatial weights for the zero part. If ``None``, uses ``W`` (the same
        weights in both parts).
    rng : numpy.random.Generator, optional
        Random number generator.
    seed : int, optional
        Random seed (used only if rng is None).
    contiguity : str, default "queen"
        Neighbor rule used when W is built from ``gdf``.
    target_pi : float, optional
        If given, an intercept shift is solved so that the mean activation
        probability ``P(u > 0)`` is ``target_pi``.
        The shift is added to ``beta_zero[0]`` (inside the filter, so the
        reported ``beta_zero`` generates ``eta_zero``).
    err_hetero : bool, default False
        Not implemented for ZINB models. If True, a warning is issued
        and the parameter is ignored (homoskedastic errors are used).
    create_gdf : bool, default False
        Whether to attach a GeoDataFrame to the output.
    geometry_type : str, default "polygon"
        Type of geometry for the GeoDataFrame.
    offset : ndarray, optional
        Added to the count part's log mean outside its filter (log exposure);
        the zero part takes none.  Returned as ``offset``; ``eta_cnt`` stays
        the count's linear predictor without it.

    Returns
    -------
    dict
        Keys: ``y``, ``d``, ``X``, ``X_zero``, ``eta_cnt``, ``eta_zero``,
        ``W_sparse``, ``W_graph``, ``W_zero_sparse``, ``W_zero_graph``,
        ``params_true``; ``eta_zero`` holds the drawn ``u``.
    """
    if alpha <= 0:
        raise ValueError("alpha must be strictly positive.")
    if err_hetero:
        import warnings

        warnings.warn(
            "err_hetero is not implemented for simulate_sar_zinb and is ignored.",
            stacklevel=2,
        )

    rng = ensure_rng(rng, seed)
    Ws, Wg = resolve_weights(W=W, gdf=gdf, n_side=n_side, contiguity=contiguity)
    nobs = Ws.shape[0]

    # Resolve selection weights
    if W_zero is not None:
        W_zero_s, W_zero_g = resolve_weights(
            W=W_zero, gdf=gdf, n_side=n_side, contiguity=contiguity
        )
    else:
        W_zero_s, W_zero_g = Ws, Wg

    if beta is None:
        beta = np.array([1.0, 0.6], dtype=float)
    beta = np.asarray(beta, dtype=float)

    if beta_zero is None:
        beta_zero = np.array([0.3, 1.0], dtype=float)
    beta_zero = np.asarray(beta_zero, dtype=float)

    # Generate design matrices if not provided
    if X is None:
        X = make_design_matrix(rng, nobs, k=max(len(beta) - 1, 0), add_intercept=True)
    else:
        X = np.asarray(X, dtype=np.float64)

    if X_zero is None:
        X_zero = make_design_matrix(
            rng, nobs, k=max(len(beta_zero) - 1, 0), add_intercept=True
        )
    else:
        X_zero = np.asarray(X_zero, dtype=np.float64)

    _check_rho_stability(rho, name="rho")
    _check_rho_stability(rho_zero, name="rho_zero")
    off = resolve_offset(offset, nobs)

    eta_sel, eta_cnt, beta_zero = _latent_parts(
        rng, Ws, W_zero_s, X, X_zero, beta, beta_zero, rho, rho_zero, alpha, target_pi
    )
    d = (eta_sel > 0).astype(np.float64)
    mu = np.exp(np.clip(eta_cnt + off, -30.0, 30.0))
    y = np.where(d == 1, rng.poisson(mu), 0).astype(np.float64)
    return _zinb_output(
        y, d, X, X_zero, eta_cnt, eta_sel, Ws, Wg, W_zero_s, W_zero_g,
        rho, rho_zero, beta, beta_zero, alpha, gdf, create_gdf, geometry_type,
        offset if offset is None else off,
    )  # fmt: skip


def _zinb_output(
    y, d, X, X_zero, eta_cnt, eta_sel, Ws, Wg, W_zero_s, W_zero_g,
    rho, rho_zero, beta, beta_zero, alpha, gdf, create_gdf, geometry_type,
    offset=None,
) -> dict:  # fmt: skip
    params_true = {
        "rho": rho,
        "rho_zero": rho_zero,
        "beta": beta,
        "beta_zero": beta_zero,
        "alpha": alpha,
    }

    out = {
        "y": y,
        "d": d,
        "X": X,
        "X_zero": X_zero,
        "eta_cnt": eta_cnt,
        "eta_zero": eta_sel,
        "W_sparse": Ws,
        "W_graph": Wg,
        "W_zero_sparse": W_zero_s,
        "W_zero_graph": W_zero_g,
        "params_true": params_true,
    }
    if offset is not None:
        out["offset"] = offset
    return _attach_optional_gdf(
        out,
        source_gdf=gdf,
        create_gdf=create_gdf,
        geometry_type=geometry_type,
    )


def _latent_parts(
    rng, Ws, W_zero_s, X, X_zero, beta, beta_zero, rho, rho_zero, alpha, target_pi
):
    """The latent two-part utilities and log-means, each disturbance propagated.

    ``u = (I - rho_zero W_zero)^{-1}(X_zero beta_zero + eps_z)``, ``eps_z``
    logistic, and ``eta = (I - rho W)^{-1}(X beta + eps)``, ``eps = log g``,
    ``g ~ Gamma(alpha, alpha)``.  ``target_pi`` shifts the zero part's intercept
    so the mean of ``P(u > 0)`` (over 256 disturbance draws) is the target.
    Returns ``(u, eta, beta_zero)``.
    """
    n = X.shape[0]
    solve_z = spatial_filter_factor(W_zero_s, rho_zero)
    beta_zero = np.array(beta_zero, dtype=float)
    if target_pi is not None:
        if not 0.0 < float(target_pi) < 1.0:
            raise ValueError(f"target_pi must lie in (0, 1); got {target_pi!r}")
        m = solve_z(X_zero @ beta_zero)
        a0 = np.asarray(solve_z(np.ascontiguousarray(X_zero[:, 0])), dtype=float)
        noise = np.asarray(solve_z(rng.logistic(size=(n, 256))))
        lo, hi = -50.0, 50.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.mean(m[:, None] + mid * a0[:, None] + noise > 0) < target_pi:
                lo = mid
            else:
                hi = mid
        beta_zero[0] += 0.5 * (lo + hi)
    u = solve_z(X_zero @ beta_zero + rng.logistic(size=n))
    from ..samplers._utils._latent_loglik import log_gamma_noise

    eps = log_gamma_noise(rng, alpha, n)
    eta = spatial_filter_factor(Ws, rho)(X @ beta + eps)
    return u, eta, beta_zero


@aspatial(simulate_sar_zinb, {"rho": 0.0, "rho_zero": 0.0}, panel_only=True)
def simulate_zinb():
    """Simulate an aspatial ZINB panel: :func:`simulate_sar_zinb` with ``rho = rho_zero = 0``.

    Panels only, as for :class:`~neighbayes.models.ZINB`: pass ``T`` and ``N``.
    """
