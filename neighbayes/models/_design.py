"""Design dispatch for the public model classes.

A public class names a process and a family (ADR 0002): ``SAR``, ``SARNegBin``,
``SEMProbit``, ``SARNegBinFlow``.  Panel structure, effects, dynamics, and the
flow restriction are constructor arguments:

``time_col`` / ``T``
    Giving time makes the model a panel; ``T=1`` is a cross-section.
``unit_effects`` / ``pair_effects``
    ``None``, ``"fixed"``, or ``"random"``; flows index their effects by pair.
    The Gaussian panels and the SAR probit and logit also take ``"spatial"``, a
    SAR on the effects, and ``"double"``, that SAR on what the covariates' unit
    means and the means' spatial lag leave.
``mundlak``
    ``True`` adds the covariates' unit means beside random effects, and
    ``"durbin"`` the means' spatial lag as well.
``time_effects``
    ``True`` adds fixed time effects (panels only).
``dynamic``
    ``True`` adds the time lag :math:`y_{t-1}`; ``"restricted"`` is the
    restricted dynamic SDM (panels only).
``separable``
    ``True`` pins :math:`\\rho_w = -\\rho_o\\rho_d` (flows only).

Every class implements its designs itself (see :mod:`._mixins._designs`,
:mod:`.cross_section.tobit` and :mod:`.cross_section.sem_probit`); this module
holds the argument validation they share.
"""

from __future__ import annotations

_UNIT_VALUES = (None, "fixed", "random")
_DYNAMIC_VALUES = (False, True, "restricted")

_NICKELL = (
    "Dynamic panels take no unit effects: within-demeaning correlates the "
    "demeaned time lag with the demeaned disturbance (Nickell 1981)."
)


def _pop_design(kw: dict, *, pair: bool = False, spatial: bool = False) -> tuple:
    """Remove and validate the effects and dynamics arguments.

    ``spatial`` admits ``unit_effects="spatial"``, random unit effects with a
    SAR of their own, for the classes that implement it; every other class
    refuses it here, so it can never pass as no effects.  :func:`_expand_double`
    has already rewritten ``"double"``.
    """
    index = "pair_effects" if pair else "unit_effects"
    other = "unit_effects" if pair else "pair_effects"
    if "effects" in kw:
        raise TypeError(
            f"effects= is not an argument; pass {index}= and time_effects= instead."
        )
    if other in kw:
        raise TypeError(
            f"{'Flow' if pair else 'This'} models index their effects with "
            f"{index!r}, not {other!r}."
        )
    unit = kw.pop(index, None)
    time = kw.pop("time_effects", False)
    dynamic = kw.pop("dynamic", False)
    if unit == "spatial" and not pair:
        if not spatial:
            raise NotImplementedError(
                "unit_effects='spatial' and 'double' are implemented for the "
                "Gaussian panels, SARProbit and SARLogit, and 'spatial' for SEMProbit."
            )
    elif unit not in _UNIT_VALUES:
        allowed = (
            "None, 'fixed', 'random', 'spatial', or 'double'"
            if spatial
            else "None, 'fixed', or 'random'"
        )
        raise ValueError(f"{index} must be {allowed}; got {unit!r}.")
    if not isinstance(time, bool):
        raise ValueError(f"time_effects must be True or False; got {time!r}.")
    if dynamic not in _DYNAMIC_VALUES:
        raise ValueError(
            f"dynamic must be False, True, or 'restricted'; got {dynamic!r}."
        )
    return unit, time, dynamic


def _expand_double(unit, mundlak) -> tuple:
    """``(unit_effects, mundlak)``, with ``"double"`` written out as its two parts."""
    if mundlak not in (False, True, "durbin"):
        raise ValueError(f"mundlak must be False, True, or 'durbin'; got {mundlak!r}.")
    if unit == "double":
        if mundlak:
            raise ValueError(
                "unit_effects='double' already adds the covariates' unit means and "
                "their spatial lag; drop mundlak."
            )
        return "spatial", "durbin"
    if mundlak and unit not in ("random", "spatial"):
        raise ValueError(
            "mundlak needs random unit effects (unit_effects='random' or 'spatial')."
        )
    return unit, mundlak


def _is_panel(kw: dict) -> bool:
    """A model is a panel when time is given; ``T=1`` is a cross-section."""
    if kw.get("time_col") is not None:
        return True
    T = kw.get("T")
    if T is None and kw.get("N") is not None:
        raise ValueError(
            "N and T are required for a matrix-mode panel; got N without T."
        )
    if T is None or int(T) == 1:
        kw.pop("T", None)
        kw.pop("N", None)
        kw.pop("time_col", None)
        if kw.pop("unit_col", None) is not None:
            raise ValueError("unit_col needs time_col: a panel is declared by time.")
        return False
    return True


def _effects_code(unit: bool, time: bool) -> int:
    """The implementations' effects code: 0 none, 1 unit/pair, 2 time, 3 both."""
    return int(unit) + 2 * int(time)


def _cross_section_only(name: str, time: bool, dynamic) -> None:
    if time:
        raise ValueError(f"{name}: time_effects needs a panel (pass time_col or T).")
    if dynamic:
        raise ValueError(f"{name}: dynamic needs a panel (pass time_col or T).")
