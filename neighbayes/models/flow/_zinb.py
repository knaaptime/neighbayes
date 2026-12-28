r"""The zero-inflated negative binomial SAR flow model (separable).

.. math::

    \eta_{z,t} = (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z, \qquad
    \eta^{\mathrm{cnt}}_t = (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C,

a structural zero with probability ``1 - logit⁻¹(η_z)`` and otherwise an NB2
count with log-mean ``η^cnt``; see :class:`SARZINBFlow`.
"""

from __future__ import annotations

from .._mixins._designs import FlowCountDesigns
from .._mixins._zinb import ZINBMixin
from ._count import _FlowCount
from ._flow import FlowModel
from ._two_part import TwoPartFlowMixin


class SARZINBFlow(TwoPartFlowMixin, FlowCountDesigns, ZINBMixin, _FlowCount, FlowModel):
    r"""Zero-inflated negative binomial SAR flow model (separable).

    .. math::

        \eta_{z,t} &= (L_{z,o} \otimes L_{z,d})^{-1} X_{z,t}\beta_z,
        \qquad z \sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\eta_z)), \\
        \eta^{\mathrm{cnt}}_t &= (L_o^{\rho} \otimes L_d^{\rho})^{-1} X_t\beta
        + \tau_t + C, \qquad y \mid z = 1 \sim \mathrm{NB2}(e^{\eta^{\mathrm{cnt}}}, \alpha),

    with :math:`L_{z,k} = I - \rho_{z,k} W_z`,
    :math:`L_k^{\rho} = I - \rho_k W` and per-cell structural zeros
    (``y = 0`` when ``z = 0``), for each of ``T`` periods (``T=1`` the
    cross-section).  ``pair_effects="random"`` and ``time_effects=True`` set pair
    and period effects on the **count** part only.  Implemented as the separable
    flow only: pass ``separable=True``.  ``ρ_{z,d}``, ``ρ_{z,o}``, ``β_z`` are the posterior's
    ``rho_d_zero``, ``rho_o_zero``, ``beta_zero``.

    Sampling: ``fit()`` runs the structured ``n × n`` Pólya–Gamma sweep
    (:mod:`neighbayes.samplers.flow._zinb`), on NumPy or
    ``backend="jax"``; ``sampler="nuts"`` fits the same model in PyMC.

    On sparse flows (active pairs averaging about one count) the zero part is
    weakly identified in a cross-section: only the shape of the count
    distribution separates structural from sampling zeros, and NB with a
    smaller α explains the zeros nearly as well.  Check ``rho_d_zero`` and
    ``rho_o_zero`` against their priors and the zero part's R-hat, or use a
    panel with pair effects, or :class:`SARHurdleNegBinFlow`.

    Parameters
    ----------
    y, X, W, T, pair_effects, time_effects, col_names, k, priors, shared_od_covariates
        As :class:`SARNegBinFlow` with ``separable=True``.
    X_zero : array-like or pandas.DataFrame, optional
        Zero-part design, time-first stacked ``(n²·T, p)``.  Default: ``X``
        (then the zero part's impacts are available). A column of ones is added if it
        has no constant.
    W_zero : libpysal.graph.Graph or scipy.sparse matrix, optional
        ``n × n`` zero-part weights.  Default: ``W``.
    priors : dict, optional
        Count keys as :class:`SARNegBinFlow` (incl.
        ``alpha_fixed``) plus ``beta_mu_zero``, ``beta_sigma_zero``,
        ``rho_lower_zero`` and ``rho_upper_zero`` for the zero part.
    """

    _pymc_likelihood = "ZeroInflatedNegativeBinomial"

    @staticmethod
    def _flow_chain(model: dict, tune: int):
        """``make_chain(rng)`` of the NumPy sampler."""
        from ...samplers.flow._zinb import zinb_flow_chain

        return lambda rng: zinb_flow_chain(**model, rng=rng)

    @staticmethod
    def _flow_chains_jax(**kwargs) -> list[dict]:
        from ...samplers.flow._zinb_jax import run_chains_jax_zinb_flow

        return run_chains_jax_zinb_flow(**kwargs)
