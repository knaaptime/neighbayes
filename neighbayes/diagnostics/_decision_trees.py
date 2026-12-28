r"""The specification search: which term a fitted model is missing, and what to fit next.

Every LM test carries an estimate of the term it tests, so the search reads two
things from each: whether the term is there, and whether it is large enough to
matter.  Against ``negligible``, the largest :math:`\rho` or :math:`\lambda` the
analyst would ignore, a term is

- *present* when its test rejects and its interval is not inside
  ``(-negligible, negligible)``;
- *negligible* when its interval is inside, whether or not its test rejects;
- *undetermined* when its test does not reject and its interval reaches beyond.

:func:`read_tests` gives the verdicts, a tree of them (:func:`get_spec`) leads to
the next model, and :func:`still_open` names what the search leaves unsettled.
The trees follow the rule of :cite:t:`anselin1996SimpleDiagnostic` with
"present" in place of "significant"; the OLS tree extends Figure 1 of
:cite:t:`knaap2026BayesianLagrangemultiplier`.
"""

from __future__ import annotations

import importlib
import importlib.util
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from scipy import stats as sp_stats

if TYPE_CHECKING:
    import pandas as pd

    from .lmtests.core import BayesianLMTestResult

__all__ = [
    "TreeNode",
    "evaluate",
    "get_spec",
    "graphviz_available",
    "read_tests",
    "render_ascii",
    "render_graphviz",
    "search",
    "still_open",
]


# ---------------------------------------------------------------------------
# What the tests say
# ---------------------------------------------------------------------------


def _verdict(p: float, low, high, alpha: float, negligible: float) -> str:
    """The verdict on a term from its test and its coefficients' intervals."""
    if np.all(np.maximum(np.abs(low), np.abs(high)) < negligible):
        return "negligible"
    return "present" if p < alpha else "undetermined"


def read_tests(
    results: Mapping[str, BayesianLMTestResult],
    alpha: float = 0.05,
    *,
    negligible: float,
) -> pd.DataFrame:
    """The size of every tested coefficient and the verdict on its term.

    A row per test and coefficient: ``size`` with its ``1 - alpha`` posterior
    interval ``lower`` to ``upper``, the test's ``p_value`` and its ``verdict``.
    A test of several coefficients calls them negligible only when each is.
    """
    import pandas as pd

    if not negligible >= 0:
        raise ValueError(f"negligible must be zero or more; got {negligible!r}.")
    z = sp_stats.norm.isf(alpha / 2.0)
    rows = {}
    for test, r in results.items():
        half = z * r.size_sd
        low, high = r.size - half, r.size + half
        verdict = _verdict(r.bayes_pvalue, low, high, alpha, negligible)
        for i, name in enumerate(r.coefs):
            rows[test, name] = (r.size[i], low[i], high[i], r.bayes_pvalue, verdict)
    index = pd.MultiIndex.from_tuples(rows, names=["test", "coefficient"])
    columns = ["size", "lower", "upper", "p_value", "verdict"]
    return pd.DataFrame(list(rows.values()), index=index, columns=columns)


# ---------------------------------------------------------------------------
# Tree primitives
# ---------------------------------------------------------------------------


@dataclass
class TreeNode:
    """A single node in a decision tree.

    Parameters
    ----------
    kind : {"test", "stronger"}
        ``"test"`` asks whether the term of the test ``tests[0]`` is present, and
        ``"stronger"`` whether the first of two tests has the smaller p-value.
    tests : tuple of str
        The tests it reads, as the diagnostics label them (e.g. ``"LM-Lag"``).
    if_true, if_false : TreeNode or str
        Where to go next. A ``str`` is a leaf, the model to fit.
    """

    kind: str
    tests: tuple[str, ...]
    if_true: Union["TreeNode", str]
    if_false: Union["TreeNode", str]
    # Auto-assigned during ``evaluate`` for stable rendering identifiers.
    _node_id: str = field(default="", repr=False)

    @property
    def label(self) -> str:
        return " p <= ".join(self.tests) + (" p" if self.kind == "stronger" else "")


#: Edge labels of each kind's two answers.
_ANSWERS = {"test": ("present", "not present"), "stronger": ("true", "false")}


def _assign_ids(node: Union[TreeNode, str], counter: list[int]) -> None:
    if isinstance(node, str):
        return
    node._node_id = f"n{counter[0]}"
    counter[0] += 1
    _assign_ids(node.if_true, counter)
    _assign_ids(node.if_false, counter)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    root: Union[TreeNode, str], terms: pd.DataFrame
) -> tuple[str, list[tuple[TreeNode, bool]]]:
    """Walk the tree by the verdicts of :func:`read_tests`.

    Returns the model at the leaf and the path to it, a node and its answer for
    each step.  A test that ``terms`` lacks counts as not present.
    """
    _assign_ids(root, [0])
    first = terms[~terms.index.get_level_values("test").duplicated()].droplevel(1)
    p, verdict = first["p_value"].to_dict(), first["verdict"].to_dict()
    answers: dict[str, Callable[..., bool]] = {
        "test": lambda a: verdict.get(a) == "present",
        "stronger": lambda a, b: p.get(a, 1.0) <= p.get(b, 1.0),
    }
    path: list[tuple[TreeNode, bool]] = []
    node: Union[TreeNode, str] = root
    while not isinstance(node, str):
        answer = answers[node.kind](*node.tests)
        path.append((node, answer))
        node = node.if_true if answer else node.if_false
    return node, path


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def _reading(terms: pd.DataFrame, test: str) -> str:
    """One test's largest coefficient and verdict, for its node."""
    rows = terms.loc[test]
    if rows["size"].isna().all():
        return f"p={rows['p_value'].iloc[0]:.3f}"
    top = rows.loc[rows["size"].abs().idxmax()]
    name = f"{top.name} " if len(rows) > 1 else ""
    return f"{name}{top['size']:.2f} [{top['lower']:.2f}, {top['upper']:.2f}]"


def render_ascii(
    root: Union[TreeNode, str],
    path: list[tuple[TreeNode, bool]],
    decision: str,
    terms: pd.DataFrame,
    title: str = "",
    notes: tuple[str, ...] = (),
) -> str:
    """Render the decision tree as an indented ASCII string.

    A ``*`` marks the path taken, whose nodes show what their tests read, and
    ``← SELECTED`` the leaf at its end.  ``notes`` follow the tree.
    """
    taken = {node._node_id: answer for node, answer in path}
    lines: list[str] = [title] if title else []

    def render(node, prefix: str, is_last: bool, edge: str | None, on_path: bool):
        connector = "" if edge is None else ("└── " if is_last else "├── ")
        start = f"{prefix}{connector}" + (f"<{edge}> " if edge else "")
        marker = " *" if on_path else ""
        if isinstance(node, str):
            lines.append(f"{start}[{node}]{marker}" + (" ← SELECTED" * on_path))
            return
        reading = ""
        if on_path and node.kind == "test" and node.tests[0] in terms.index:
            reading = f"  {_reading(terms, node.tests[0])}"
        lines.append(f"{start}{node.label}{marker}{reading}")
        below = prefix + ("    " if is_last else "│   ") if edge else ""
        answer = taken.get(node._node_id)
        yes, no = _ANSWERS[node.kind]
        render(node.if_true, below, False, yes, on_path and answer is True)
        render(node.if_false, below, True, no, on_path and answer is False)

    render(root, "", True, None, on_path=True)
    return "\n".join([*lines, *notes])


def graphviz_available() -> bool:
    """Return True if the optional ``graphviz`` package is importable."""
    return importlib.util.find_spec("graphviz") is not None


def render_graphviz(
    root: Union[TreeNode, str],
    path: list[tuple[TreeNode, bool]],
    decision: str,
    terms: pd.DataFrame,
    title: str = "",
    notes: tuple[str, ...] = (),
    theme: str | Any = "default",
) -> Any:
    """Render the decision tree as a ``graphviz.Digraph``.

    The path taken has thicker, colored edges and filled nodes, which show what
    their tests read; the chosen leaf is highlighted.  ``notes`` go under the
    tree.  Three built-in themes are provided (``"default"``, ``"minimal"``,
    ``"dark"``), and a :class:`~neighbayes.diagnostics._decision_style.GraphTheme`
    gives full control.

    Requires the optional ``graphviz`` Python package.
    """
    from ._decision_style import get_theme

    graphviz = importlib.import_module("graphviz")
    taken = {node._node_id: answer for node, answer in path}
    t = get_theme(theme)

    dot = graphviz.Digraph()
    for k, v in t.graph_attrs().items():
        dot.attr("graph", **{k: v})
    if title or notes:
        dot.attr(
            label="\n".join([title, *notes]).strip(),
            labelloc="t",
            fontsize=t.title_fontsize,
            fontcolor=t.title_fontcolor,
        )
    leaves = iter(range(10_000))

    def add(node, parent: str | None, edge: str, on_path: bool) -> None:
        if isinstance(node, str):
            node_id, label = f"leaf{next(leaves)}", node
            style = (t.leaf_chosen if on_path else t.leaf_other).as_dict()
        else:
            node_id, label = node._node_id, node.label
            style = (t.test_node if node.kind == "test" else t.predicate_node).as_dict()
            if on_path and node.kind == "test" and node.tests[0] in terms.index:
                label = f"{label}\n{_reading(terms, node.tests[0])}"
            if on_path and t.node_on_path is not None:
                style |= {**t.node_on_path.as_dict(), "shape": style["shape"]}
        dot.node(node_id, label=label, **style)
        if parent is not None:
            edge_style = t.edge_on_path if on_path else t.edge_off_path
            dot.edge(parent, node_id, label=edge, **edge_style.as_dict())
        if not isinstance(node, str):
            answer = taken.get(node_id)
            yes, no = _ANSWERS[node.kind]
            add(node.if_true, node_id, yes, on_path and answer is True)
            add(node.if_false, node_id, no, on_path and answer is False)

    add(root, None, "", on_path=True)
    return dot


# ---------------------------------------------------------------------------
# The trees
# ---------------------------------------------------------------------------
#
# A plain LM test is valid when the other terms are absent; a robust one stays
# valid when the other is locally present, and pays for it in power.  So the
# robust pair is consulted only when both plain tests find their term:
#
# - neither term is present: keep the fitted model;
# - one is: add it;
# - both are: add the one whose robust test still finds it.  If both a lag and
#   an error are, fit the SDM; otherwise the smaller robust p-value decides.
#
# The SDM and SDEM are the largest models.  No model has both a lag and an
# error process, so a fit that needs both goes to the SDM.


def _test(name: str, if_true, if_false) -> TreeNode:
    return TreeNode("test", (name,), if_true, if_false)


def _settle(a: str, b: str, to_a: str, to_b: str, to_both) -> TreeNode:
    """Both plain tests find their term, and the robust tests ``a`` and ``b`` pick."""
    return _test(
        a,
        _test(b, to_both, to_a),
        _test(b, to_b, TreeNode("stronger", (a, b), to_a, to_b)),
    )


def _ols_tree(p: str) -> TreeNode:
    """The OLS tree: the lag, the error process and ``WX``.

    The lag and the error together go to their robust pair, whether or not
    ``WX`` is also present; the SAR or SEM fit then tests ``WX``.  At the OLS fit
    the lag score is the error score plus β̂ᵀ times the WX score, and the error
    and WX scores are uncorrelated.  So the error and ``WX`` are already robust to
    each other, and Koley and Bera's lag robust to ``WX`` is LM-Error, which the
    lag-and-``WX`` branch has found not present: ``WX`` goes ahead if its robust
    test finds it, and otherwise the smaller p-value of the two decides.
    """
    pair = (f"{p}LM-Error", f"{p}Robust-LM-WX")
    lag_wx = _test(pair[1], "SLX", TreeNode("stronger", pair, "SAR", "SLX"))
    return _test(
        f"{p}LM-Lag",
        _test(
            f"{p}LM-Error",
            _settle(f"{p}Robust-LM-Lag", f"{p}Robust-LM-Error", "SAR", "SEM", "SDM"),
            _test(f"{p}LM-WX", lag_wx, "SAR"),
        ),
        _test(
            f"{p}LM-Error",
            _test(f"{p}LM-WX", "SDEM", "SEM"),
            _test(f"{p}LM-WX", "SLX", "OLS"),
        ),
    )


def _sar_tree(p: str) -> TreeNode:
    """``WX`` and the error both lead to the SDM, which nests the SAR and the SEM."""
    return _test(f"{p}LM-WX", "SDM", _test(f"{p}LM-Error", "SDM", "SAR"))


def _sem_tree(p: str) -> TreeNode:
    """The lag and ``WX``.

    With both present the stronger goes first: the SDM would drop the error
    process the SEM has fitted, and the SDEM tests the lag again.
    """
    pair = (f"{p}Robust-LM-Lag", f"{p}Robust-LM-WX")
    stronger = TreeNode("stronger", pair, "SDM", "SDEM")
    return _test(
        f"{p}LM-Lag",
        _test(f"{p}LM-WX", _settle(*pair, "SDM", "SDEM", stronger), "SDM"),
        _test(f"{p}LM-WX", "SDEM", "SEM"),
    )


def _slx_tree(p: str) -> TreeNode:
    robust = (f"{p}Robust-LM-Lag-SDM", f"{p}Robust-LM-Error-SDEM")
    return _test(
        f"{p}LM-Lag",
        _test(f"{p}LM-Error", _settle(*robust, "SDM", "SDEM", "SDM"), "SDM"),
        _test(f"{p}LM-Error", "SDEM", "SLX"),
    )


def _glm_tree(family: str, p: str) -> TreeNode:
    r"""A GLM's tests, read as a pair (:mod:`.lmtests.cross_sectional_glm`).

    ``family`` is the aspatial class (``"Logit"``, ``"Probit"``, ``"NegBin"``),
    whose SAR, SEM and SDEM classes the leaves name.  At the GLM null the
    SAR's score splits into the spillover term (``Robust-LM-Lag``) and the
    error term (``LM-Error``, the SEM's score), and ``Robust-LM-Error``
    tests whether they move in the proportion one :math:`\rho` implies:

    - spillover, with the error term in proportion → the SAR;
    - spillover, out of proportion → the SDEM, separate parameters for the
      covariates' spillover and the clustering, either of which may be zero;
    - error alone, out of proportion → the SEM; in proportion, the data cannot
      tell the SEM from the SAR, whose spillover would have stayed undetectable.

    The full test (``LM-Lag``) and ``LM-SARMA`` are reported beside the tree.
    """
    sar, sem, sdem = f"SAR{family}", f"SEM{family}", f"SDEM{family}"
    return _test(
        f"{p}Robust-LM-Lag",
        _test(f"{p}Robust-LM-Error", sdem, sar),
        _test(
            f"{p}LM-Error",
            _test(f"{p}Robust-LM-Error", sem, f"{sem} or {sar}"),
            family,
        ),
    )


def _flow_tree(p: str) -> TreeNode:
    """The three outcome lags jointly against the three error lags jointly.

    No flow model has both.  Under strong dependence each robust test finds the
    other's term, and a fit of each model tells them apart, so the tree names
    one only when a single robust test finds its term.
    """
    a, b = f"{p}Robust-LM-Flow-Joint", f"{p}Robust-LM-Flow-Error"
    either = "SARFlow or SEMFlow"
    pair = _test(a, _test(b, either, "SARFlow"), _test(b, "SEMFlow", either))
    return _test(
        f"{p}LM-Flow-Joint",
        _test(f"{p}LM-Flow-Error", pair, "SARFlow"),
        _test(f"{p}LM-Flow-Error", "SEMFlow", "OLSFlow"),
    )


@dataclass(frozen=True)
class _Search:
    """A fitted model's tree and the terms it leaves out.

    ``terms`` maps each term to its plain test and its robust one, whose reading
    replaces the plain one's where the path consulted it.
    """

    tree: Callable[[str], TreeNode]
    terms: dict[str, tuple[str, ...]]


_SEARCHES: dict[str, _Search] = {
    "OLS": _Search(
        _ols_tree,
        {
            "lag": ("LM-Lag", "Robust-LM-Lag"),
            "error": ("LM-Error", "Robust-LM-Error"),
            "WX": ("LM-WX", "Robust-LM-WX"),
        },
    ),
    "SAR": _Search(_sar_tree, {"WX": ("LM-WX",), "error": ("LM-Error",)}),
    "SEM": _Search(
        _sem_tree,
        {"lag": ("LM-Lag", "Robust-LM-Lag"), "WX": ("LM-WX", "Robust-LM-WX")},
    ),
    "SLX": _Search(
        _slx_tree,
        {
            "lag": ("LM-Lag", "Robust-LM-Lag-SDM"),
            "error": ("LM-Error", "Robust-LM-Error-SDEM"),
        },
    ),
    # The largest models: the SDM keeps its error term open, and the SDEM's lag
    # leads to the SDM.
    "SDM": _Search(
        lambda p: _test(f"{p}LM-Error-SDM", "SDM", "SDM"), {"error": ("LM-Error-SDM",)}
    ),
    "SDEM": _Search(
        lambda p: _test(f"{p}LM-Lag-SDEM", "SDM", "SDEM"), {"lag": ("LM-Lag-SDEM",)}
    ),
    **{
        family: _Search(
            partial(_glm_tree, family),
            {"spillover": ("Robust-LM-Lag",), "error": ("LM-Error",)},
        )
        for family in ("Logit", "Probit", "NegBin")
    },
    "OLSFlow": _Search(
        _flow_tree,
        {
            "lag": ("LM-Flow-Joint", "Robust-LM-Flow-Joint"),
            "error": ("LM-Flow-Error", "Robust-LM-Flow-Error"),
        },
    ),
}

#: The terms each model has, by the head of its name.
_HOLDS = {
    "SAR": {"lag", "spillover"},
    "SEM": {"error"},
    "SLX": {"WX"},
    "SDM": {"lag", "WX"},
    "SDEM": {"error", "WX", "spillover"},
}


def get_spec(model_type: str, prefix: str = "") -> TreeNode | str:
    """The decision tree of a fitted ``model_type``, or its name if it has none.

    ``prefix`` is that of its test labels, ``"Panel-"`` for a panel: static,
    random-effects and dynamic panels share the cross-section's trees, whose
    leaves name the process.
    """
    entry = _SEARCHES.get(model_type)
    return model_type if entry is None else entry.tree(prefix)


def still_open(
    model_type: str,
    decision: str,
    path: list[tuple[TreeNode, bool]],
    terms: pd.DataFrame,
    prefix: str = "",
) -> dict[str, str]:
    """The terms the recommended model lacks that are not negligible, and their tests."""
    entry = _SEARCHES.get(model_type)
    if entry is None:
        return {}
    read = {test for node, _ in path for test in node.tests}
    holds = set().union(
        *(v for k, v in _HOLDS.items() for name in decision.split(" or ")
          if name.startswith(k))
    )  # fmt: skip
    out = {}
    for term, tests in entry.terms.items():
        labels = [prefix + t for t in tests if prefix + t in terms.index]
        if term in holds or not labels:
            continue
        test = next((t for t in reversed(labels) if t in read), labels[0])
        if terms.loc[test, "verdict"].iloc[0] != "negligible":
            out[term] = test
    return out


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


def search(
    model_type: str,
    results: Mapping[str, BayesianLMTestResult],
    alpha: float = 0.05,
    format: str = "graphviz",
    *,
    negligible: float,
) -> Any:
    """Read a fit's tests and return the model to fit next, as ``format`` asks.

    ``"model"`` is its name, ``"table"`` the readings of :func:`read_tests`, and
    ``"ascii"`` and ``"graphviz"`` the tree with the path taken.  Without the
    ``graphviz`` package the last warns and returns the ASCII tree.
    """
    if format not in ("graphviz", "ascii", "model", "table"):
        raise ValueError(
            f"unknown format {format!r}; expected 'graphviz', 'ascii', 'model' or "
            "'table'"
        )
    terms = read_tests(results, alpha, negligible=negligible)
    if format == "table":
        return terms
    prefix = "Panel-" if any(test.startswith("Panel-") for test in results) else ""
    root = get_spec(model_type, prefix)
    decision, path = evaluate(root, terms)
    if format == "model":
        return decision
    notes = tuple(
        f"Still open, {term}: {_reading(terms, test)}, {terms.loc[test, 'verdict'].iloc[0]}"
        for term, test in still_open(model_type, decision, path, terms, prefix).items()
    )
    title = f"{model_type}: what is missing, with less than {negligible:g} negligible"
    if format == "graphviz":
        if graphviz_available():
            return render_graphviz(root, path, decision, terms, title, notes)
        warnings.warn(
            "graphviz package is not installed; falling back to ASCII "
            "rendering. Install with `pip install graphviz` (and the "
            "system 'graphviz' binary) to enable graph output.",
            UserWarning,
            stacklevel=3,
        )
    return render_ascii(root, path, decision, terms, title, notes)
