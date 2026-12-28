r"""The SAR hurdle negative binomial flow model (separable).

.. math::

    \eta_{z,t} &= (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z
        + \tau_{z,t} + C_z, \qquad
    P(y > 0) = \mathrm{logit}^{-1}(\eta_z), \\
    \eta^{\mathrm{c}}_t &= (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C, \qquad
    y \mid y > 0 \sim \mathrm{NB2}(e^{\eta^{\mathrm{c}}}, \alpha)
    \text{ truncated at } 0,

with :math:`L_{z,k} = I - \rho_{z,k} W_z` and
:math:`L_k^{\rho} = I - \rho_k W`.  A panel's pair and period effects enter
**both** parts.  The zero part is fit to the observed ``d = 1(y > 0)``,
so unlike the flow ZINB it is identified on sparse flows; the price is that a
zero is not split into "closed" and "open but quiet".
"""

from __future__ import annotations

from .._mixins._designs import FlowCountDesigns
from .._mixins._hurdle import HurdleMixin
from ..priors import FlowPanelHurdlePriors
from ._count import _FlowCount
from ._flow import FlowModel
from ._two_part import TwoPartFlowMixin


class SARHurdleNegBinFlow(
    TwoPartFlowMixin, FlowCountDesigns, HurdleMixin, _FlowCount, FlowModel
):
    r"""SAR hurdle negative binomial flow model (separable).

    .. math::

        \eta_{z,t} = (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z
        + \tau_{z,t} + C_z,
        \qquad
        \eta^{\mathrm{c}}_t = (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C,

    ``P(y > 0) = logit⁻¹(η_z)`` and ``y | y > 0`` a zero-truncated NB2 with
    log-mean ``η^c``, for each of ``T`` periods (``T=1`` the cross-section).
    Implemented as the separable flow only: pass ``separable=True``.
    ``pair_effects="random"`` and ``time_effects=True`` set pair and period
    effects on **both** parts: in the zero part a pair effect absorbs the pair's baseline chance of
    any flow, so ``β_z`` is identified from the weeks in which a pair switches
    between zero and positive; in the count part it absorbs the pair's usual
    volume.  The parts share no parameters.  ``ρ_{z,d}``, ``ρ_{z,o}``, ``β_z``
    are the posterior's ``rho_d_zero``, ``rho_o_zero``, ``beta_zero``.

    Sampling: ``fit()`` runs the structured ``n × n`` Pólya–Gamma sweep
    (:mod:`neighbayes.samplers.flow._hurdle`), on NumPy or
    ``backend="jax"``; ``sampler="nuts"`` fits the same model in PyMC.

    Parameters
    ----------
    y, X, W, T, pair_effects, time_effects, col_names, k, shared_od_covariates
        As :class:`SARNegBinFlow` with ``separable=True``.
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part design, time-first stacked ``(n²·T, p)``.  Default: ``X``
        (then the zero part's flow impacts are available). A column of ones is added if
        it has no constant.
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        ``n × n`` zero-part weights.  Default: ``W``.
    priors : dict, optional
        See :class:`~neighbayes.models.priors.FlowPanelHurdlePriors`; the count
        priors are centered on the positive flows.
    """

    _priors_cls = FlowPanelHurdlePriors
    _needs_positive = True
    _pymc_likelihood = "HurdleNegativeBinomial"

    def _init_separable(self) -> None:
        self._binary_effects_design(self._N, self._T)

    @staticmethod
    def _flow_chain(model: dict, tune: int):
        """``make_chain(rng)`` of the NumPy sampler."""
        from ...samplers.flow._hurdle import hurdle_flow_chain

        return lambda rng: hurdle_flow_chain(**model, tune=tune, rng=rng)

    @staticmethod
    def _flow_chains_jax(**kwargs) -> list[dict]:
        from ...samplers.flow._hurdle_jax import run_chains_jax_hurdle_flow

        return run_chains_jax_hurdle_flow(**kwargs)
