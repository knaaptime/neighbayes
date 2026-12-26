r"""The zero-inflated NB2 panel without spatial dependence.

.. math::

    z_{it} &\sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(X_{z,it} \beta_z)), \\
    \eta_t &= X_t \beta + c + \tau_t, \qquad
    y_{it} \mid z_{it} = 1 \sim \mathrm{NB2}(e^{\eta_{it}}, \alpha),
    \quad y_{it} \mid z_{it} = 0 = 0,

stacked time-first over ``T`` periods of ``N`` units.  Structural zeros are per
period; ``X_zero`` may vary over time (add period dummies to it for period
effects in the zero part).  ``unit_effects="random"`` and ``time_effects=True``
set random unit effects and period effects on the **count** part only; the
zero part has none (a unit effect there would compete with the zero
process for the same information).  ``β_z`` is the posterior's ``beta_zero``.

:class:`ZINB` is the aspatial baseline of :class:`~neighbayes.models.SARZINB`'s
panel, and is implemented for panels only.  It defaults to the Pólya–Gamma Gibbs
sampler of :mod:`neighbayes.samplers.polya_gamma._zinb`; ``sampler="nuts"`` fits the
same model in PyMC.
"""

from __future__ import annotations

from ..._lazy_deps import xr
from ...samplers._registry import register
from .._mixins._count_panel import CountPanelFEMixin
from .._mixins._designs import CountDesigns
from .._mixins._two_part_count import TwoPartCountMixin
from .._mixins._zero_part import ZeroPartMixin
from .._mixins._zinb import ZINBMixin
from ..base import SpatialModel
from ..priors import PanelZINBPriors


class ZINB(
    TwoPartCountMixin,
    CountDesigns,
    ZINBMixin,
    ZeroPartMixin,
    CountPanelFEMixin,
    SpatialModel,
):
    """Zero-inflated negative binomial panel without spatial dependence.

    Implemented for panels only: pass ``time_col`` (formula mode) or ``T``
    (matrix mode).  The arguments are :class:`~neighbayes.models.SARZINB`'s;
    ``W`` (``N × N``) is required, though the aspatial model does not use it.
    """

    _DESIGNS = {"panel": {}}
    _zero_part = True
    _has_panel = True
    _priors_cls = _panel_priors_cls = PanelZINBPriors
    _gibbs_key: tuple[str, str] | None = ("zinb", "panel")
    _pymc_likelihood = "ZeroInflatedNegativeBinomial"

    def _fit_gibbs(self, **run) -> xr.DataTree:
        """Sample via Pólya–Gamma Gibbs (registry entry ``("zinb", "panel")``)."""
        from ...samplers._utils._polyagamma import require_polyagamma
        from ...samplers.polya_gamma._zinb import zinb_panel_chain

        require_polyagamma()
        data, fe = self._gibbs_data(), self._count_fe_spec()
        priors = self._with_period_priors(self._count_priors())

        def make_chain(rng):
            return zinb_panel_chain(**data, fe=fe, priors=priors, rng=rng)

        return self._assemble_count_idata(self._run_count_chains(make_chain, **run))


register(
    "zinb",
    "panel",
    backends={"numpy"},
    options={"store_effects"},
)
