r"""The two-part count models without a latent disturbance: the panels and the flows.

Each part has a design, its effects and, in a flow, a spatial filter
:math:`F`:

.. math::

    \eta^z = F_z(X_z\beta_z + D_g c_z) + D_\tau\tau_z, \qquad
    \eta = F(X\beta + D_g c) + D_\tau\tau + o,

with :math:`\pi = \mathrm{logit}^{-1}(\eta^z)` and :math:`o` the offset.  The
zero-inflated models have effects in the count part only, the hurdles in both.
:class:`TwoPartCountMixin` builds the PyMC model and one draw's predictors; the
flows supply :math:`F` (:mod:`neighbayes.models.flow._two_part`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytensor.tensor as pt

from ..._lazy_deps import pm
from .._base._nb import nb_alpha_rv
from .._base._shared import beta_prior_rv


class TwoPartCountMixin:
    """The PyMC model and per-draw predictors of a ZINB or hurdle model.

    Hosts provide ``_X`` and ``_Z``, the effects of
    :class:`~neighbayes.models._mixins._count_panel.CountPanelFEMixin` and
    ``_count_priors``.
    """

    #: The PyMC distribution of the counts, taking ``psi``, ``mu`` and ``alpha``.
    _pymc_likelihood: str

    def _model_coords(self, extra: Optional[dict] = None) -> dict:
        coords = super()._model_coords(extra)
        coords.update(self._fe_coords())
        coords["coefficient_zero"] = list(self._sel_feature_names)
        return coords

    def _gibbs_data(self) -> dict:
        Z = np.ascontiguousarray(self._Z, dtype=np.float64)
        return super()._gibbs_data() | {"Z": Z}

    def _pymc_filter(self, b, zero: bool = False):
        """``F b`` for one part, its spatial parameters given their priors."""
        return b

    def _filter_at(self, g: int, b: np.ndarray, zero: bool = False) -> np.ndarray:
        """``F b`` for one part at posterior draw ``g``."""
        return b

    def _build_pymc_model(self) -> pm.Model:
        """The same model and priors as the Gibbs sampler, in PyMC."""
        pr = self._count_priors()
        X_t = pt.as_tensor_variable(self._X.astype(np.float64))
        Z_t = pt.as_tensor_variable(self._Z.astype(np.float64))
        with pm.Model(coords=self._model_coords()) as model:
            beta = beta_prior_rv("beta", pr.beta_mu, pr.beta_cov, dims="coefficient")
            beta_zero = beta_prior_rv(
                "beta_zero", pr.beta_mu_zero, pr.beta_cov_zero, dims="coefficient_zero"
            )
            inner, outer = self._pymc_fe_terms()
            eta = self._pymc_filter(pt.dot(X_t, beta) + inner) + outer
            inner = outer = 0.0
            if self._zero_effects:
                inner, outer = self._pymc_fe_terms(True, self._sel_fe_priors())
            eta_zero = self._pymc_filter(pt.dot(Z_t, beta_zero) + inner, True) + outer
            getattr(pm, self._pymc_likelihood)(
                "obs",
                psi=pm.math.sigmoid(eta_zero),
                mu=pt.exp(self._with_offset(eta)),
                alpha=nb_alpha_rv(pr.alpha_fixed, pr.alpha_nu, pr.alpha_sigma),
                observed=self._y_int_vec,
            )
        return model

    def _part_etas(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """``(η_z, η)`` at draw ``g``."""
        inner, outer = self._effects_at(g, True)
        rhs = self._Z @ self._flat_draw("beta_zero")[g] + inner
        eta_zero = self._filter_at(g, rhs, True) + outer
        inner, outer = self._effects_at(g, False)
        rhs = self._X @ self._flat_draw("beta")[g] + inner
        return eta_zero, self._with_offset(self._filter_at(g, rhs) + outer)

    def _effects_at(self, g: int, zero: bool) -> tuple:
        """One part's effects at draw ``g``, ``(inner, outer)``: the unit (pair)
        effects, their posterior mean if that is all the fit stored, and the
        period effects."""
        inner = outer = 0.0
        if zero and not self._zero_effects:
            return inner, outer
        if self._fe_groups:
            name = self._effect_name(zero=zero)
            if name in self._idata.posterior.data_vars:
                c = self._flat_draw(name)[g]
            else:
                c = self._idata[self._effect_name("_summary", zero)]["mean"].values
            inner = c[self._row_group]
        if self._fe_periods:
            outer = self._D_tau @ self._flat_draw(self._time_name(zero=zero))[g]
        return inner, outer
