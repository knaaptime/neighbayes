r"""Unit (or pair) and period effects for the count panels, without dummies.

The within transform that gives the Gaussian panels their fixed effects
(Frisch–Waugh–Lovell) does not carry to a log link, so the count panels keep the
raw counts and carry the effects as parameters:

* **Unit effects** ``c`` (one per spatial unit; pair effects, one per
  origin–destination pair, in a flow panel) are random effects.  They join the
  covariates: ``η_t = X_tβ + c + τ_t`` in an aspatial panel, and inside the
  filter in a spatial one, where persistent unobservables propagate as the
  covariates do (the space–time steady state).  They are **partially pooled**:
  ``c_g ~ N(μ, σ²)`` with the sd σ learned (half-t(3, ``unit_effect_sd_scale``)
  prior), so a unit seen in few periods is shrunk toward the common mean in
  proportion to how little its data say.  They are stored as a unit (pair)
  index, never as columns of ``X``.
* **Period effects** ``τ`` join the coefficient block under a fixed prior
  (there are too few to learn their sd): ``T − 1`` of them (first period the
  baseline) beside unit effects, all ``T`` without (the intercept is then
  absorbed).

``effects``: ``0`` none, ``1`` unit (pair) effects, ``2`` period effects,
``3`` both.

Unit effects absorb nothing: the intercept and time-invariant columns stay in
the design, identified by between-group variation and anchoring the level (a
fixed-prior effect that absorbed the intercept left the filter's amplification
of the level unconstrained, and ρ drifted to a degenerate mode near 1).  Period
effects absorb the columns that vary only over time.  With ``mundlak=True`` the
group means of the time-varying columns are added to the design (Mundlak 1978),
which absorbs a correlation between the effects and ``X``; their coefficients
are not reported as effects.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Optional

import numpy as np

from ..._lazy_deps import pm, pt, xr
from .._base._nb import nb_alpha_fixed
from ..priors import CountGibbsPriors

#: Per-draw unit (pair) effects are kept when they fit in this many bytes.
_GROUP_DRAWS_MAX_BYTES = 500 * 1024**2
#: The effects a sampler reports only by their mean and sd when they do not fit.
_LARGE_EFFECTS = ("group_effect", "group_effect_zero", "pair_effect")


def _resolve_count_effects(effects) -> int:
    from .._base._panel import _resolve_effects

    if isinstance(effects, (np.integer,)):
        effects = int(effects)
    return _resolve_effects(effects)


def require_counts(y, cls_name: str) -> np.ndarray:
    """Validate and coerce a response to non-negative integer counts."""
    y_arr = np.asarray(y)
    if not np.issubdtype(y_arr.dtype, np.integer):
        y_rounded = np.round(y_arr).astype(np.int64)
        if not np.allclose(y_arr, y_rounded):
            raise ValueError(
                f"{cls_name} requires integer-valued observations; got dtype "
                f"{y_arr.dtype} with non-integer values."
            )
        y_arr = y_rounded
    if np.any(y_arr < 0):
        raise ValueError(f"{cls_name} requires non-negative integer observations.")
    return y_arr


def _panel_column_kinds(M: np.ndarray, n_groups: int, T: int):
    """``(period_only, time_varying)`` masks of a time-first stacked design."""
    A = np.asarray(M, dtype=np.float64).reshape(T, n_groups, -1)
    tol = 1e-10 * np.maximum(np.abs(A).max(axis=(0, 1)), 1.0)
    period_only = np.all(np.abs(A - A[:, :1]) <= tol, axis=(0, 1))
    time_varying = ~np.all(np.abs(A - A[:1]) <= tol, axis=(0, 1))
    return period_only, time_varying


def effects_design(M, names, n_groups: int, T: int, effects: int, mundlak, W=None):
    """A design under group (pooled) and period effects.

    Period effects absorb the columns constant across groups within every
    period; beside unit effects (``T − 1`` period effects) the first constant
    column stays as the baseline level.  Unit effects absorb nothing.  With
    ``mundlak`` and unit effects, the unit means of the time-varying columns
    are appended (``{x}_mean``); ``mundlak="durbin"`` appends their spatial
    lag as well (``W_{x}_mean``, Debarsy 2012), which needs the units' ``W``.

    Returns
    -------
    M_new, names_new, keep, mundlak_names, absorbed_slopes
        ``keep`` indexes the raw columns kept (``None`` when all are), and
        ``absorbed_slopes`` names the absorbed non-constant columns.
    """
    M = np.asarray(M, dtype=np.float64)
    names = list(names)
    groups = effects in (1, 3)
    periods = effects in (2, 3) and T > 1
    period_only, time_varying = _panel_column_kinds(M, n_groups, T)
    absorbed = np.zeros(M.shape[1], dtype=bool)
    if periods:
        absorbed = period_only.copy()
        if groups:
            const = np.flatnonzero(
                period_only & np.all(M == M[:1], axis=0) & (M[0] != 0)
            )
            if const.size:
                absorbed[const[0]] = False
    keep = np.flatnonzero(~absorbed)
    slopes = [
        names[j] for j in np.flatnonzero(absorbed) if not np.allclose(M[:, j], M[0, j])
    ]
    M_new, names_new = M[:, keep], [names[j] for j in keep]
    mundlak_names: list[str] = []
    if mundlak and groups:
        tv = [j for j in keep if time_varying[j]]
        if tv:
            means = M.reshape(T, n_groups, -1)[:, :, tv].mean(axis=0)
            mundlak_names = [f"{names[j]}_mean" for j in tv]
            if mundlak == "durbin":
                if W is None:
                    raise ValueError("mundlak='durbin' needs the units' weights.")
                means = np.hstack([means, np.asarray(W @ means)])
                mundlak_names = mundlak_names + [f"W_{names[j]}_mean" for j in tv]
            M_new = np.hstack([M_new, np.tile(means, (T, 1))])
            names_new = names_new + mundlak_names
    return M_new, names_new, (keep if absorbed.any() else None), mundlak_names, slopes


def _pooled_moments(moments: np.ndarray, dims: list[str], coords: dict) -> xr.Dataset:
    """One mean and sd from each of several equally long chains'.

    ``moments`` has shape ``(chains, 2, ...)``, the mean and then the sd.
    """
    means, sds = moments[:, 0], moments[:, 1]
    sd = np.sqrt((sds**2).mean(axis=0) + means.var(axis=0))
    return xr.Dataset({"mean": (dims, means.mean(axis=0)), "sd": (dims, sd)}, coords)


def carries_level(M: np.ndarray) -> bool:
    """Whether a design spans the constant: an intercept, or dummies summing to one."""
    M = np.asarray(M, dtype=np.float64)
    if not M.shape[1]:
        return False
    if np.any(np.all(M == M[:1], axis=0) & (M[0] != 0)):
        return True
    scale = np.linalg.norm(M, axis=0)
    M = M / np.where(scale > 0, scale, 1.0)
    one = np.ones(M.shape[0])
    rest = one - M @ np.linalg.lstsq(M, one, rcond=None)[0]
    return bool(np.linalg.norm(rest) < 1e-8 * np.sqrt(one.size))


def log_rate(y, offset=None) -> float:
    """``log(mean(y) / mean(exposure))``, the level of a count's log mean net of
    its ``offset`` (a log exposure): ``log(mean(y))`` without one."""
    level = float(np.log(max(float(np.mean(y)), 1e-3)))
    if offset is None:
        return level
    o = np.asarray(offset, dtype=np.float64)
    top = float(o.max())  # the exposure's units may overflow exp
    return level - top - float(np.log(np.mean(np.exp(o - top))))


class CountPanelFEMixin:
    """Fixed-effect bookkeeping, priors and Gibbs driver for count panels.

    The host class builds its pooled base first (``effects=0``, so ``_X`` and
    ``_y`` are the raw design and counts) and then calls
    :meth:`_init_count_fe`.
    """

    #: Whether the spatial filter acts on the mean alone, so that the covariates
    #: identify its parameters: the count flows', not the latent models'.
    _filters_mean: bool = False
    # Count likelihoods carry no Jacobian; the Lee & Yu adjustments are Gaussian.
    _lee_yu: bool = False
    #: What the effects index: units here, pairs in the flow panels.
    _effect_index: str = "unit"
    #: Whether a two-part model's zero part takes the effects too.
    _zero_effects: bool = False
    #: Whether to warn of units with no count in any period; a binary panel's
    #: units that never change outcome are routine, and informed the same way.
    _warn_empty_groups: bool = True

    def _effect_name(self, suffix: str = "", zero: bool = False) -> str:
        """``unit_effect`` (or ``pair_effect``) plus ``suffix``; ``_zero`` last in the zero part."""
        return f"{self._effect_index}_effect{suffix}{'_zero' if zero else ''}"

    @staticmethod
    def _time_name(suffix: str = "", zero: bool = False) -> str:
        """``time_effect`` plus ``suffix``; ``_zero`` last in the zero part."""
        return f"time_effect{suffix}{'_zero' if zero else ''}"

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _init_count_fe(
        self, effects: int, n_groups: int, T: int, mundlak=False
    ) -> None:
        effects = _resolve_count_effects(effects)
        if effects in (1, 3) and T < 2:
            raise ValueError(
                f"{self._effect_index.capitalize()} effects need T >= 2; got T={T}."
            )
        if mundlak not in (False, True, "durbin"):
            raise ValueError(
                f"mundlak must be False, True, or 'durbin'; got {mundlak!r}."
            )
        if mundlak and effects not in (1, 3):
            raise ValueError(f"mundlak needs {self._effect_index} effects.")
        self._count_effects = effects
        self._n_groups = int(n_groups)
        self._T_count = int(T)
        self._mundlak = bool(mundlak)
        self._mundlak_durbin = mundlak == "durbin"

        names = list(self._feature_names)
        self._design_feature_names = list(names)
        X_new, names_new, keep, mundlak_names, slopes = effects_design(
            self._X,
            names,
            n_groups,
            T,
            effects,
            mundlak,
            W=self._W_sparse if mundlak == "durbin" else None,
        )
        self._X, self._feature_names = X_new, names_new
        self._beta_keep: Optional[np.ndarray] = keep
        self._mundlak_names = mundlak_names
        if slopes:
            warnings.warn(
                f"{slopes} vary only over time and are absorbed by the period "
                "effects; their coefficients are not identified.",
                UserWarning,
                stacklevel=3,
            )
        if self._filters_mean and self._X.shape[1] == 0:
            raise ValueError(
                "No covariate is left after the period effects, so the spatial "
                "parameters are not identified: the count model filters only the "
                "mean."
            )

        self._fe_groups = effects in (1, 3)
        self._require_level(self._X)
        self._fe_periods = effects in (2, 3) and T > 1
        self._row_group = (
            np.tile(np.arange(n_groups, dtype=np.intp), T) if self._fe_groups else None
        )
        # Beside group effects the first period is the baseline (the intercept
        # carries the level); without them every period gets an effect, the
        # period effects having absorbed the intercept.
        self._n_tau = 0
        self._D_tau = None
        if self._fe_periods:
            self._n_tau = T - 1 if self._fe_groups else T
            t0 = T - self._n_tau
            D = np.zeros((n_groups * T, self._n_tau))
            for t in range(t0, T):
                D[t * n_groups : (t + 1) * n_groups, t - t0] = 1.0
            self._D_tau = D

        if self._fe_groups and self._warn_empty_groups:
            totals = np.bincount(
                self._row_group,
                weights=np.asarray(self._count_y(), dtype=np.float64),
                minlength=n_groups,
            )
            n_zero = int(np.sum(totals == 0))
            if n_zero:
                warnings.warn(
                    f"{n_zero} of {n_groups} {self._effect_index}s have zero counts in every "
                    "period; their effects are informed only by the pooled "
                    "effect distribution.",
                    UserWarning,
                    stacklevel=3,
                )

    def _require_level(self, design, zero: bool = False) -> None:
        """Refuse pooled effects whose design leaves the level to them.

        Their mean is a constant, not a parameter.  Inside a spatial filter ρ
        then takes up whatever level it misses, with no sign in the fit.
        """
        key = self._effect_name("_mu", zero)
        if not self._fe_groups or carries_level(design):
            return
        if self.priors.get(key) is None:
            part = "zero part's design" if zero else "design"
            raise ValueError(
                f"Random {self._effect_index} effects have mean zero, so the {part} "
                "must carry the level: add an intercept column, or set the "
                f"effects' mean with priors={{{key!r}: ...}}."
            )

    @property
    def _nonintercept_indices(self) -> list[int]:
        """Non-constant design columns, without the Mundlak group means."""
        skip = set(getattr(self, "_mundlak_names", ()))
        out = []
        for j, name in enumerate(self._feature_names):
            col = self._X[:, j]
            if name in skip or name.lower() == "intercept" or np.allclose(col, col[0]):
                continue
            out.append(j)
        return out

    def _count_y(self) -> np.ndarray:
        return self._y_int_vec

    @property
    def _period_labels(self) -> list[str]:
        return [f"t{t}" for t in range(self._T_count - self._n_tau, self._T_count)]

    def _fe_coords(self) -> dict:
        coords = {}
        if self._fe_periods:
            coords["time"] = self._period_labels
        if self._fe_groups:
            coords[self._effect_index] = list(range(self._n_groups))
        return coords

    def _count_fe_priors(self) -> dict:
        """Unit (pair) and period effect priors on the log scale.

        ``unit_effect ~ N(μ, σ²)``, σ learned under a half-t(3,
        ``unit_effect_sd_scale``) prior (default scale 1); ``μ`` defaults to 0,
        the design carrying the level (:meth:`_require_level`).
        ``time_effect ~ N(0, 2.5²)`` when it measures a shift from the baseline
        period (unit effects present), ``N(log mean(y), 2.5²)`` when it is each
        period's level, net of the offset (:func:`log_rate`).  Override with
        ``unit_effect_mu``, ``unit_effect_sd_scale``, ``time_effect_mu`` and
        ``time_effect_sigma`` (``pair_effect_*`` in the flow panels).
        """
        return self._effect_priors(
            log_rate(self._count_y(), getattr(self, "_offset", None))
        )

    def _effect_priors(self, level: float, zero: bool = False) -> dict:
        """The effect priors under their public keys (the zero part's end in
        ``_zero``), returned under the index-free keys the samplers read."""
        p = self.priors
        time_mu = 0.0 if self._fe_groups else level
        return {
            "effect_mu": float(p.get(self._effect_name("_mu", zero), 0.0)),
            "effect_sd_scale": float(p.get(self._effect_name("_sd_scale", zero), 1.0)),
            "time_effect_mu": float(p.get(self._time_name("_mu", zero), time_mu)),
            "time_effect_sigma": float(p.get(self._time_name("_sigma", zero), 2.5)),
        }

    @staticmethod
    def _group_spec(row_group, n_groups: int, fp: dict):
        """Pooled unit (pair) effects: the sd starts at its prior scale and is learned."""
        from ...samplers._utils._group_effects import GroupEffects

        scale = fp["effect_sd_scale"]
        return GroupEffects(
            row_group, n_groups, fp["effect_mu"], scale, sigma_scale=scale
        )

    def _count_fe_spec(self):
        from ...samplers._utils._glm_equation import CountPanelFE

        groups = None
        if self._fe_groups:
            groups = self._group_spec(
                self._row_group, self._n_groups, self._count_fe_priors()
            )
        return CountPanelFE(groups=groups, D_tau=self._D_tau)

    @property
    def _n_group_effects(self) -> int:
        """How many unit (pair) effects a draw holds."""
        return self._n_groups if self._fe_groups else 0

    def _store_group_draws(
        self, store: Optional[bool], chains: int, draws: int
    ) -> bool:
        """Whether to keep every draw of the unit (pair) effects."""
        if store is not None:
            return bool(store)
        nbytes = 8 * self._n_group_effects * chains * draws
        if nbytes > _GROUP_DRAWS_MAX_BYTES:
            warnings.warn(
                f"Per-draw {self._effect_index} effects would take "
                f"{nbytes / 1024**2:.0f} MB; storing their posterior mean and sd "
                "only (pass store_effects=True to keep every draw).",
                UserWarning,
                stacklevel=3,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Priors
    # ------------------------------------------------------------------

    def _count_priors(self, live=None) -> CountGibbsPriors:
        """The resolved priors, shared by NUTS and Gibbs.

        ``beta`` gets the Gelman et al. (2008) default on the log scale
        (:func:`~neighbayes.models._base._shared.gelman_default_beta_cov`): the
        intercept at average inputs has scale 10 about 0 and each slope scale
        ``2.5 / (2 sd(x_j))``, a full covariance on the design's own
        coefficients.  ``alpha`` gets a half-t(``alpha_nu``, ``alpha_sigma``),
        default half-t(3, 2.5), unless ``alpha_fixed`` holds it
        (:mod:`neighbayes.models._base._nb`).  The defaults read the rows of the
        mask ``live`` only.
        """
        X, y = (self._X, None) if live is None else (self._X[live], self._y[live])
        beta_mu, beta_cov = self._resolved_beta_cov(X, link="log", y=y)
        p = self.priors
        return CountGibbsPriors(
            beta_mu=beta_mu,
            beta_cov=beta_cov,
            alpha_sigma=float(p.get("alpha_sigma", 2.5)),
            alpha_nu=float(p.get("alpha_nu", 3.0)),
            alpha_fixed=nb_alpha_fixed(p),
            rho_bounds=self._rho_bounds(),
            rho_bounds_zero=self._rho_bounds("_zero"),
        )

    def _rho_bounds(self, suffix: str = "") -> tuple[float, float]:
        p = self.priors
        return (
            float(p.get(f"rho_lower{suffix}", -0.999)),
            float(p.get(f"rho_upper{suffix}", 0.999)),
        )

    def _with_period_priors(self, priors: CountGibbsPriors) -> CountGibbsPriors:
        """``priors`` with each part's period effects following its coefficients."""
        from ...samplers._utils._beta_prior import append_independent

        parts = [("", self._count_fe_priors())]
        if self._zero_effects:
            parts.append(("_zero", self._sel_fe_priors()))
        new = {}
        for suffix, fp in parts:
            mu = np.full(self._n_tau, fp["time_effect_mu"])
            sd = np.full(self._n_tau, fp["time_effect_sigma"])
            at_mu, at_cov = f"beta_mu{suffix}", f"beta_cov{suffix}"
            new[at_mu] = np.concatenate([getattr(priors, at_mu), mu])
            new[at_cov] = append_independent(getattr(priors, at_cov), sd)
        return replace(priors, **new)

    # ------------------------------------------------------------------
    # Gibbs
    # ------------------------------------------------------------------

    def _count_filter(self):
        """The spatial filter of a materialized design; none for the panels."""
        from ...samplers._utils._glm_equation import NoFilter

        return NoFilter()

    def _gibbs_data(self) -> dict:
        """The counts, design and offset as the samplers take them."""
        return {
            "y": self._count_y().astype(np.float64),
            "X": np.ascontiguousarray(self._X, dtype=np.float64),
            "offset": getattr(self, "_offset", None),
        }

    def _run_count_chains(
        self,
        make_chain,
        *,
        draws: int,
        tune: int,
        chains: int,
        random_seed: Optional[int],
        n_jobs: int = -1,
        progressbar: bool = True,
        thin: int = 1,
        store_effects: Optional[bool] = None,
        log_likelihood: bool = False,
        finish=None,
    ) -> list[dict]:
        """Each chain's draws, from the NumPy chain objects ``make_chain(rng)`` builds."""
        from ...samplers._utils._seeds import spawn_chain_seeds
        from ...samplers._utils._sweeps import run_sweep_chains

        keep = self._store_group_draws(store_effects, chains, draws // thin)
        return run_sweep_chains(
            make_chain,
            seeds=spawn_chain_seeds(random_seed, chains),
            draws=draws,
            tune=tune,
            thin=thin,
            pointwise=log_likelihood,
            summarize=() if keep else _LARGE_EFFECTS,
            finish=finish,
            n_jobs=n_jobs,
            progressbar=progressbar,
            model_type=type(self).__name__,
        )

    def _fit_negbin_gibbs(self, **run) -> xr.DataTree:
        """Pólya–Gamma Gibbs on the materialized design
        (:mod:`neighbayes.samplers.polya_gamma`); ``run`` as :meth:`_run_count_chains`."""
        from ...samplers._utils._glm_equation import count_equation
        from ...samplers._utils._polyagamma import require_polyagamma
        from ...samplers.polya_gamma._negbin import PGNegBinChain, warn_pg_information

        require_polyagamma()
        data, filt, fe = self._gibbs_data(), self._count_filter(), self._count_fe_spec()
        priors = self._with_period_priors(self._count_priors())
        y, offset = data["y"], data["offset"]

        def make_chain(rng):
            eq = count_equation(**data, filt=filt, fe=fe, priors=priors, rng=rng)
            return PGNegBinChain(y, eq, priors, rng, offset)

        results = self._run_count_chains(
            make_chain,
            finish=lambda chain: {"pg_information_ratio": chain.information_ratio()},
            **run,
        )
        warn_pg_information(
            [r["pg_information_ratio"] for r in results],
            float(np.median([r["alpha"][-1] for r in results])),
            float(np.mean(y)),
        )
        return self._assemble_count_idata(results)

    def _effect_names(self) -> dict:
        """The effects in the samplers' output: each one's posterior name and dimensions."""
        index = self._effect_index
        return {
            "time_effect": ("time_effect", ["time"]),
            "group_effect": (f"{index}_effect", [index]),
        }

    def _assemble_count_idata(self, results: list[dict]) -> xr.DataTree:
        """Store the chains' draws as the model's posterior.

        ``results`` are the draws of any of the count samplers, on either backend.
        They hold each ρ, ``beta``, ``alpha``, the effects of
        :meth:`_effect_names` with the sds (``{effect}_sd``) of those that are
        learned, and ``log_lik`` if asked for; a zero part's names end in
        ``_zero``.  An effect kept only as ``{effect}_moments`` goes to
        ``{name}_summary``.
        """
        from ...samplers._utils._idata import gibbs_to_inference_data

        first, coords = results[0], self._model_coords()

        def stack(key):
            return np.stack([r[key] for r in results])

        rhos = sorted(
            (name for name in first if name.startswith("rho_")),
            key=lambda name: (name.endswith("_zero"), name),
        )
        names = [*rhos, "beta", "beta_zero", "alpha"]
        post = {name: stack(name) for name in names if name in first}
        dims = {"beta": ["coefficient"]}
        if "beta_zero" in first:
            dims["beta_zero"] = ["coefficient_zero"]
        summaries = {}
        for zero in ("", "_zero"):
            for key, (name, axes) in self._effect_names().items():
                if f"{key}_sd{zero}" in first:
                    post[f"{name}_sd{zero}"] = stack(f"{key}_sd{zero}")
                if f"{key}{zero}" in first:
                    post[f"{name}{zero}"] = stack(f"{key}{zero}")
                    dims[f"{name}{zero}"] = axes
                if f"{key}{zero}_moments" in first:
                    summaries[f"{name}_summary{zero}"] = _pooled_moments(
                        stack(f"{key}{zero}_moments"),
                        axes,
                        {axis: coords[axis] for axis in axes},
                    )
        self._idata = gibbs_to_inference_data(
            posterior_samples=post,
            log_likelihood={"obs": stack("log_lik")} if "log_lik" in first else None,
            observed_data={"obs": self._count_y()},
            coords={axis: coords[axis] for axes in dims.values() for axis in axes},
            dims=dims,
        )
        for name, summary in summaries.items():
            self._idata[name] = summary
        return self._idata

    # ------------------------------------------------------------------
    # PyMC terms and posterior helpers
    # ------------------------------------------------------------------

    def _pymc_fe_terms(self, zero: bool = False, fe_priors: Optional[dict] = None):
        """Inside a ``pm.Model``: the effects' parts of the log-mean, ``(inner, outer)``.

        ``inner`` joins the covariates before the filter — the unit (pair)
        effects; ``outer`` is added after it — the period effects.  Either is 0
        when absent.  ``zero`` and ``fe_priors`` (keys as
        :meth:`_count_fe_priors`) name and price a second set of effects (the
        hurdle's zero part, ``*_zero``).
        """
        fp = self._count_fe_priors() if fe_priors is None else fe_priors
        inner = outer = 0.0
        if self._fe_groups:
            # Pooled effects, non-centered: c = μ + σ·z keeps NUTS off the funnel.
            index = self._effect_index
            sd = pm.HalfStudentT(
                self._effect_name("_sd", zero), nu=3.0, sigma=fp["effect_sd_scale"]
            )
            raw = pm.Normal(self._effect_name("_raw", zero), 0.0, 1.0, dims=index)
            c = pm.Deterministic(
                self._effect_name(zero=zero), fp["effect_mu"] + sd * raw, dims=index
            )
            inner = c[self._row_group]
        if self._fe_periods:
            tau = pm.Normal(
                self._time_name(zero=zero),
                mu=fp["time_effect_mu"],
                sigma=fp["time_effect_sigma"],
                dims="time",
            )
            outer = outer + pt.dot(pt.as_tensor_variable(self._D_tau), tau)
        return inner, outer

    def _fe_draws(self, n_draws: int):
        """Per-draw ``(inner, outer)`` effect parts, as :meth:`_pymc_fe_terms`.

        Each is an ``(n_draws, N·T)`` array, or ``None`` when absent.
        """
        post = self._idata.posterior
        inner = outer = None
        if self._fe_groups:
            name = self._effect_name()
            if name not in post.data_vars:
                raise RuntimeError(
                    f"posterior_predictive needs per-draw {self._effect_index} "
                    "effects, which this fit stored only as a summary; refit with "
                    "store_effects=True."
                )
            c = post[name].values.reshape(-1, self._n_groups)[:n_draws]
            inner = c[:, self._row_group]
        if self._fe_periods:
            tau = post["time_effect"].values.reshape(-1, self._n_tau)[:n_draws]
            outer = tau @ self._D_tau.T
        return inner, outer

    def _count_draw(self, rng, eta: np.ndarray, alpha: Optional[float]) -> np.ndarray:
        lam = np.exp(np.clip(eta, -50.0, 50.0))
        if alpha is None:
            raise ValueError("alpha is required for NegBin posterior_predictive")
        return rng.negative_binomial(alpha, alpha / (alpha + lam)).astype(np.float64)
