r"""The hurdle NB2 panel without spatial dependence.

.. math::

    P(y_{it} > 0) &= \mathrm{logit}^{-1}(X_{z,it}\beta_z + c_{z,i} + \tau_{z,t}), \\
    \eta_t &= X_t\beta + c + \tau_t, \qquad
    y_{it} \mid y_{it} > 0 \sim \mathrm{NB2}(e^{\eta_{it}}, \alpha)
    \text{ truncated at } 0,

stacked time-first over ``T`` periods of ``N`` units.  ``unit_effects="random"``
and ``time_effects=True`` set unit and period effects on **both** parts.  In the
zero part a unit effect absorbs
each unit's baseline chance of a positive count, so ``β_z`` is identified from
within-unit switches between zero and positive periods (units that never
switch carry no information on ``β_z`` and their effects are bounded by the
prior); in the count part it absorbs each unit's usual volume.  The parts
share no parameters (linking them through correlated unit effects is a planned
extension), so the posterior factorizes.  ``β_z`` is the posterior's
``beta_zero``.

:class:`HurdleNegBin` is the aspatial baseline of
:class:`~neighbayes.models.SARHurdleNegBin`'s panel, and is implemented for
panels only.  It defaults to the Pólya–Gamma Gibbs sampler of
:mod:`neighbayes.samplers.polya_gamma._hurdle`; ``sampler="nuts"`` fits the same
model in PyMC.
"""

from __future__ import annotations

from ..._lazy_deps import xr
from ...samplers._registry import register
from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import CountDesigns
from .._mixins._hurdle import HurdleMixin
from .._mixins._two_part_count import TwoPartCountMixin
from .._mixins._zero_part import ZeroPartMixin
from ..base import SpatialModel
from ..priors import PanelHurdlePriors


class HurdleNegBin(
    TwoPartCountMixin,
    CountDesigns,
    HurdleMixin,
    ZeroPartMixin,
    CountPanelFEMixin,
    SpatialModel,
):
    """Hurdle negative binomial panel without spatial dependence.

    Implemented for panels only: pass ``time_col`` (formula mode) or ``T``
    (matrix mode).  The arguments are
    :class:`~neighbayes.models.SARHurdleNegBin`'s; ``W`` (``N × N``) is
    required, though the aspatial model does not use it.
    """

    _DESIGNS = {"panel": {}}
    _zero_part = True
    _needs_positive = True
    _has_panel = True
    _priors_cls = _panel_priors_cls = PanelHurdlePriors
    _gibbs_key: tuple[str, str] | None = ("hurdle", "panel")
    _pymc_likelihood = "HurdleNegativeBinomial"

    def _fit_gibbs(self, **run) -> xr.DataTree:
        """Sample via Pólya–Gamma Gibbs (registry entry ``("hurdle", "panel")``)."""
        from ...samplers._utils._polyagamma import require_polyagamma
        from ...samplers.polya_gamma._hurdle import hurdle_panel_chain

        require_polyagamma()
        data, tune = self._gibbs_data(), run["tune"]
        fe, fe_zero = self._count_fe_spec(), self._sel_fe_spec()
        priors = self._with_period_priors(self._count_priors())

        def make_chain(rng):
            return hurdle_panel_chain(
                **data, fe=fe, fe_zero=fe_zero, priors=priors, tune=tune, rng=rng
            )

        return self._assemble_count_idata(self._run_count_chains(make_chain, **run))


register(
    "hurdle",
    "panel",
    backends={"numpy"},
    options={"store_effects"},
)
