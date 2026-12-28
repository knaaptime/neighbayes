r"""Static Gaussian panels, with or without unit and period effects.

One kernel draws them all.  With :math:`X_t` the covariates,

.. math::
    y_t = \rho W y_t + X_t \beta_1 + W X_t \beta_2 + \alpha + \tau_t + u_t,
    \qquad u_t = \lambda W u_t + \varepsilon_t,

and each process fixes what it lacks:

========  ==============  =================  ================
Process   :math:`\rho`    :math:`\lambda`    :math:`\beta_2`
========  ==============  =================  ================
OLS       0               0                  0
SLX       0               0                  free
SAR       free            0                  0
SDM       free            0                  free
SEM       0               free               0
SDEM      0               free               free
========  ==============  =================  ================

The unit effects are :math:`\alpha = \bar X \gamma + W \bar X \delta + v`,
:math:`v = \lambda_\alpha W v + e`, :math:`e \sim N(0, \sigma_\alpha^2 I)`.
``"fixed"`` and ``"random"`` effects are :math:`e` alone, ``"spatial"`` ones
:math:`v`, and ``"double"`` ones all of it.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .utils import (
    _hetero_scale,
    _maybe_geodataframe,
    _time_effects,
    ensure_rng,
    make_design_matrix,
    panel_index,
    resolve_weights,
    spatial_filter_factor,
)

#: The share of a covariate's variance that is constant within a unit when the
#: effects follow its unit means; without one the means would be sampling error.
_BETWEEN_SHARE = 0.5


def _panel_finalize(
    y_list: list[np.ndarray], X_list: list[np.ndarray], N: int, T: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    y = np.concatenate(y_list)
    X = np.vstack(X_list)
    idx_df = panel_index(N, T)
    return y, X, {"unit": idx_df["unit"].to_numpy(), "time": idx_df["time"].to_numpy()}


def _solve(Ws: sp.csr_matrix, coef: float):
    """``v -> (I - coef W)^-1 v``; the identity at zero."""
    return spatial_filter_factor(Ws, coef) if coef else lambda v: v


def _simulate_panel(
    N: int,
    T: int,
    *,
    params: dict,
    beta1: np.ndarray,
    beta2: np.ndarray = (),
    rho: float = 0.0,
    lam: float = 0.0,
    sigma: float = 1.0,
    sigma_alpha: float = 0.5,
    unit_effect_lam: float = 0.0,
    mean_beta: np.ndarray | None = None,
    time_effect_sd: float = 0.0,
    err_hetero: bool = False,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    W=None,
    gdf=None,
    contiguity: str = "queen",
    create_gdf: bool = False,
    geometry_type: str = "polygon",
    wide: bool = False,
) -> dict:
    """The kernel of the module docstring, stacked by period, then unit.

    ``params`` holds the process's own true parameters, to which the scales and
    the effects' are added.  ``mean_beta`` is :math:`(\\gamma, \\delta)`.

    Returns
    -------
    dict
        Keys: ``y``, ``X``, ``unit``, ``time``, ``W_sparse``, ``W_graph``,
        ``params_true``.
    """
    rng = ensure_rng(rng, seed)
    Ws, Wg = resolve_weights(W=W, gdf=gdf, contiguity=contiguity)
    if Ws.shape[0] != N:
        raise ValueError("N must match W/gdf unit count.")
    k = max(len(beta1) - 1, 0)
    if len(beta2) not in (0, k):
        raise ValueError("len(beta2) must match number of non-intercept regressors.")

    effects = rng.normal(0.0, sigma_alpha, N)
    tau = _time_effects(rng, T, time_effect_sd)
    between = None if mean_beta is None else rng.standard_normal((N, k))
    designs, noise = [], []
    for _ in range(T):
        Xt = make_design_matrix(rng, N, k=k, add_intercept=True)
        if between is not None:
            Xt[:, 1:] = (
                np.sqrt(_BETWEEN_SHARE) * between
                + np.sqrt(1.0 - _BETWEEN_SHARE) * Xt[:, 1:]
            )
        scale = _hetero_scale(Xt, sigma) if err_hetero else sigma
        designs.append(Xt)
        noise.append(scale * rng.standard_normal(N))

    effects = _solve(Ws, unit_effect_lam)(effects)
    params = params | {"sigma": sigma, "unit_effect_sd": sigma_alpha}
    if unit_effect_lam:
        params["unit_effect_lam"] = unit_effect_lam
    if mean_beta is not None:
        means = np.mean(designs, axis=0)[:, 1:]
        effects = effects + np.hstack([means, Ws @ means]) @ mean_beta
        params["mean_beta"] = mean_beta

    outcome, error = _solve(Ws, rho), _solve(Ws, lam)
    ys = []
    for Xt, shift, eps in zip(designs, tau, noise, strict=True):
        lagged = Ws @ Xt[:, 1:] @ beta2 if len(beta2) else 0.0
        ys.append(outcome(Xt @ beta1 + lagged + effects + shift + error(eps)))
    y, X, idx = _panel_finalize(ys, designs, N, T)
    return _maybe_geodataframe(
        y=y,
        X=X,
        idx=idx,
        N=N,
        T=T,
        Ws=Ws,
        Wg=Wg,
        params_true=params,
        create_gdf=create_gdf,
        gdf=gdf,
        geometry_type=geometry_type,
        wide=wide,
    )


def _coefficients(beta, default: list[float]) -> np.ndarray:
    return np.asarray(default if beta is None else beta, dtype=float)


def _simulate_ols_panel_fe(N: int, T: int, beta=None, **design) -> dict:
    """Pooled data: ``W`` sets the units but enters no equation."""
    beta = _coefficients(beta, [1.0, 2.0])
    return _simulate_panel(N, T, params={"beta": beta}, beta1=beta, **design)


def _simulate_slx_panel_fe(N: int, T: int, beta1=None, beta2=None, **design) -> dict:
    """``y_t = X_t beta1 + W X_t beta2 + alpha + eps_t``."""
    beta1, beta2 = _coefficients(beta1, [1.0, 2.0]), _coefficients(beta2, [0.8])
    params = {"beta1": beta1, "beta2": beta2}
    return _simulate_panel(N, T, params=params, beta1=beta1, beta2=beta2, **design)


def _simulate_sar_panel_fe(
    N: int, T: int, rho: float = 0.4, beta=None, **design
) -> dict:
    """``y_t = (I - rho W)^-1 (X_t beta + alpha + eps_t)``."""
    beta = _coefficients(beta, [1.0, 2.0])
    params = {"rho": rho, "beta": beta}
    return _simulate_panel(N, T, params=params, rho=rho, beta1=beta, **design)


def _simulate_sem_panel_fe(
    N: int, T: int, lam: float = 0.4, beta=None, **design
) -> dict:
    """``y_t = X_t beta + alpha + (I - lam W)^-1 eps_t``."""
    beta = _coefficients(beta, [1.0, 2.0])
    params = {"lam": lam, "beta": beta}
    return _simulate_panel(N, T, params=params, lam=lam, beta1=beta, **design)


def _simulate_sdm_panel_fe(
    N: int, T: int, rho: float = 0.4, beta1=None, beta2=None, **design
) -> dict:
    """``y_t = (I - rho W)^-1 (X_t beta1 + W X_t beta2 + alpha + eps_t)``."""
    beta1, beta2 = _coefficients(beta1, [1.0, 2.0]), _coefficients(beta2, [0.8])
    params = {"rho": rho, "beta1": beta1, "beta2": beta2}
    return _simulate_panel(
        N, T, params=params, rho=rho, beta1=beta1, beta2=beta2, **design
    )


def _simulate_sdem_panel_fe(
    N: int, T: int, lam: float = 0.4, beta1=None, beta2=None, **design
) -> dict:
    """``y_t = X_t beta1 + W X_t beta2 + alpha + (I - lam W)^-1 eps_t``."""
    beta1, beta2 = _coefficients(beta1, [1.0, 2.0]), _coefficients(beta2, [0.8])
    params = {"lam": lam, "beta1": beta1, "beta2": beta2}
    return _simulate_panel(
        N, T, params=params, lam=lam, beta1=beta1, beta2=beta2, **design
    )
