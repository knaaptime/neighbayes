"""The specification search: verdicts, trees and renderers, from made-up tests."""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.diagnostics import _decision_trees as dt
from neighbayes.diagnostics.lmtests.core import _lm_result

# Estimate and standard deviation of a one-coefficient test, read at
# negligible = 0.1 and alpha = 0.05.
STRONG = (0.30, 0.05)  # present
WEAK = (0.30, 0.10)  # present, with a larger p-value than STRONG
SMALL = (0.04, 0.01)  # rejects, and its interval is inside: negligible
ZERO = (0.00, 0.02)  # negligible
VAGUE = (0.15, 0.10)  # does not reject, interval reaches beyond: undetermined
VAGUER = (0.05, 0.10)  # undetermined, with a larger p-value than VAGUE


def _test(estimate, sd, scale=None, coefs=("rho",)):
    """The test whose estimate and standard deviations are these."""
    estimate, sd = np.atleast_1d(estimate), np.atleast_1d(sd)
    V = np.diag(1.0 / sd**2)
    g = np.tile(V @ estimate, (3, 1))
    return _lm_result(g, V, coefs, test_type="made_up", size_scale=scale)


def _search(model, readings, fmt="model", negligible=0.1, prefix=""):
    results = {prefix + name: _test(*r) for name, r in readings.items()}
    return dt.search(model, results, format=fmt, negligible=negligible)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reading, verdict",
    [
        (STRONG, "present"),
        (WEAK, "present"),
        (SMALL, "negligible"),
        (ZERO, "negligible"),
        (VAGUE, "undetermined"),
    ],
)
def test_a_verdict_joins_size_and_significance(reading, verdict):
    terms = dt.read_tests({"LM-Lag": _test(*reading)}, negligible=0.1)
    assert terms["verdict"].tolist() == [verdict]
    size, lower, upper = terms.iloc[0][["size", "lower", "upper"]]
    np.testing.assert_allclose(size, reading[0], atol=1e-12)
    np.testing.assert_allclose((upper - lower) / 2, 1.959964 * reading[1], rtol=1e-6)


def test_at_zero_the_search_goes_by_significance_alone():
    for reading in (STRONG, WEAK, SMALL, ZERO, VAGUE):
        r = _test(*reading)
        verdict = dt.read_tests({"LM-Lag": r}, negligible=0.0)["verdict"].iloc[0]
        assert verdict == ("present" if r.bayes_pvalue < 0.05 else "undetermined")


def test_several_coefficients_are_negligible_only_together():
    """Sizes are on the scale of rho, and one large coefficient keeps the term."""
    names = ("W*a", "W*b")
    small = _test([0.4, 0.4], [0.1, 0.1], scale=np.array([0.1, 0.1]), coefs=names)
    mixed = _test([0.4, 0.4], [0.1, 0.1], scale=np.array([0.1, 1.0]), coefs=names)
    terms = dt.read_tests({"LM-WX": small, "Robust-LM-WX": mixed}, negligible=0.1)
    assert (terms.loc["LM-WX", "verdict"] == "negligible").all()
    assert (terms.loc["Robust-LM-WX", "verdict"] == "present").all()
    np.testing.assert_allclose(terms.loc["LM-WX", "size"], 0.04)


@pytest.mark.parametrize("bad", [-0.1, np.nan])
def test_negligible_must_be_a_size(bad):
    with pytest.raises(ValueError, match="negligible must be zero or more"):
        dt.read_tests({"LM-Lag": _test(*STRONG)}, negligible=bad)


# ---------------------------------------------------------------------------
# The trees
# ---------------------------------------------------------------------------

# (fitted model, its two plain tests, their robust pair, where each leads, both)
_PAIR_TREES = [
    ("OLS", ("LM-Lag", "LM-Error"), ("Robust-LM-Lag", "Robust-LM-Error"),
     ("SAR", "SEM", "SDM")),
    ("SEM", ("LM-Lag", "LM-WX"), ("Robust-LM-Lag", "Robust-LM-WX"),
     ("SDM", "SDEM", None)),
    ("SLX", ("LM-Lag", "LM-Error"),
     ("Robust-LM-Lag-SDM", "Robust-LM-Error-SDEM"), ("SDM", "SDEM", "SDM")),
]  # fmt: skip

# Readings of (plain a, plain b, robust a, robust b), and where they lead.
_CASES = {
    "neither": ((ZERO, ZERO, ZERO, ZERO), "stay"),
    "neither determined": ((VAGUE, VAGUE, VAGUE, VAGUE), "stay"),
    "a rejects but is negligible": ((SMALL, ZERO, SMALL, ZERO), "stay"),
    "a alone": ((STRONG, ZERO, STRONG, ZERO), "a"),
    "a alone, robust silent": ((STRONG, VAGUE, VAGUE, VAGUE), "a"),
    "b alone": ((SMALL, STRONG, ZERO, STRONG), "b"),
    "robust only": ((ZERO, ZERO, STRONG, STRONG), "stay"),
    "both, robust a": ((STRONG, STRONG, STRONG, VAGUE), "a"),
    "both, robust b": ((STRONG, STRONG, VAGUE, STRONG), "b"),
    "both, robust a negligible": ((STRONG, STRONG, SMALL, WEAK), "b"),
    "both, neither robust, a stronger": ((STRONG, STRONG, VAGUE, VAGUER), "a"),
    "both, neither robust, b stronger": ((STRONG, STRONG, VAGUER, VAGUE), "b"),
    "both present": ((STRONG, STRONG, WEAK, STRONG), "both"),
}


@pytest.mark.parametrize("prefix", ["", "Panel-"])
@pytest.mark.parametrize("model, plain, robust, leaves", _PAIR_TREES)
@pytest.mark.parametrize("readings, expected", _CASES.values(), ids=_CASES)
def test_trees_of_two_terms(prefix, model, plain, robust, leaves, readings, expected):
    """A lone term is added, and the robust pair settles two."""
    a, b, both = leaves
    both = both or b  # no model holds both beside the fit; b's test is stronger
    leaf = {"stay": model, "a": a, "b": b, "both": both}[expected]
    tests = dict(zip(plain + robust, readings, strict=True))
    assert _search(model, tests, prefix=prefix) == leaf


@pytest.mark.parametrize("prefix", ["", "Panel-"])
@pytest.mark.parametrize(
    "model, readings, leaf",
    [
        # The OLS tree reads WX too.
        ("OLS", {"LM-WX": STRONG}, "SLX"),
        ("OLS", {"LM-WX": SMALL}, "OLS"),
        ("OLS", {"LM-Error": STRONG, "LM-WX": WEAK}, "SDEM"),
        # The lag and WX: Koley and Bera's pair, whose lag test is LM-Error here.
        ("OLS", {"LM-Lag": STRONG, "LM-WX": STRONG, "Robust-LM-WX": WEAK,
                 "LM-Error": VAGUE}, "SLX"),
        ("OLS", {"LM-Lag": STRONG, "LM-WX": STRONG, "Robust-LM-WX": VAGUER,
                 "LM-Error": VAGUE}, "SAR"),
        ("OLS", {"LM-Lag": STRONG, "LM-WX": STRONG, "Robust-LM-WX": VAGUE,
                 "LM-Error": VAGUER}, "SLX"),
        # All three: the lag and the error settle it, and the next fit tests WX.
        ("OLS", {"LM-Lag": STRONG, "LM-Error": STRONG, "LM-WX": STRONG,
                 "Robust-LM-Lag": VAGUE, "Robust-LM-Error": STRONG}, "SEM"),
        # The SDM nests the SAR with WX and the SEM.
        ("SAR", {"LM-WX": STRONG, "LM-Error": ZERO}, "SDM"),
        ("SAR", {"LM-WX": ZERO, "LM-Error": WEAK}, "SDM"),
        ("SAR", {"LM-WX": VAGUE, "LM-Error": SMALL}, "SAR"),
        ("SDM", {"LM-Error-SDM": STRONG}, "SDM"),
        ("SDEM", {"LM-Lag-SDEM": STRONG}, "SDM"),
        ("SDEM", {"LM-Lag-SDEM": SMALL}, "SDEM"),
    ],
)  # fmt: skip
def test_the_other_trees(prefix, model, readings, leaf):
    assert _search(model, readings, prefix=prefix) == leaf


@pytest.mark.parametrize("family", ["Logit", "Probit", "NegBin"])
@pytest.mark.parametrize(
    "present, leaf",
    [
        ((), "{f}"),
        (("Robust-LM-Lag",), "SAR{f}"),
        (("Robust-LM-Lag", "LM-Error"), "SAR{f}"),
        (("Robust-LM-Lag", "LM-Error", "Robust-LM-Error"), "SDEM{f}"),
        (("LM-Error", "Robust-LM-Error"), "SEM{f}"),
        (("LM-Error",), "SEM{f} or SAR{f}"),
    ],
)
def test_glm_trees_read_the_tests_as_a_pair(family, present, leaf):
    """The spillover and error tests, read jointly, name the GLM's form."""
    tests = ("Robust-LM-Lag", "LM-Error", "Robust-LM-Error")
    readings = {t: STRONG if t in present else ZERO for t in tests}
    assert _search(family, readings) == leaf.format(f=family)


@pytest.mark.parametrize("prefix", ["", "Panel-"])
@pytest.mark.parametrize(
    "lags, errors, robust_lags, robust_errors, leaf",
    [
        (ZERO, SMALL, STRONG, STRONG, "OLSFlow"),
        (STRONG, VAGUE, VAGUE, VAGUE, "SARFlow"),
        (ZERO, STRONG, VAGUE, VAGUE, "SEMFlow"),
        (STRONG, STRONG, STRONG, VAGUE, "SARFlow"),
        (STRONG, STRONG, SMALL, STRONG, "SEMFlow"),
        # Both robust tests find their term, or neither does: fit the two.
        (STRONG, STRONG, STRONG, WEAK, "SARFlow or SEMFlow"),
        (STRONG, STRONG, VAGUE, VAGUER, "SARFlow or SEMFlow"),
    ],
)
def test_the_flow_tree_names_one_model_only_when_one_robust_test_does(
    prefix, lags, errors, robust_lags, robust_errors, leaf
):
    readings = {
        "LM-Flow-Joint": lags,
        "LM-Flow-Error": errors,
        "Robust-LM-Flow-Joint": robust_lags,
        "Robust-LM-Flow-Error": robust_errors,
    }
    assert _search("OLSFlow", readings, prefix=prefix) == leaf


def test_a_test_the_data_do_not_identify_finds_nothing():
    """Without a covariate that varies by pair the robust flow tests are NaN."""
    with pytest.warns(RuntimeWarning, match="cannot tell"):
        nan = _lm_result(np.zeros((3, 1)), np.zeros((1, 1)), ("rho",), test_type="x")
    results = {t: _test(*STRONG) for t in ("LM-Flow-Joint", "LM-Flow-Error")}
    results |= {"Robust-LM-Flow-Joint": nan, "Robust-LM-Flow-Error": nan}
    assert (
        dt.search("OLSFlow", results, format="model", negligible=0.1)
        == "SARFlow or SEMFlow"
    )
    assert "p=nan" in dt.search("OLSFlow", results, format="ascii", negligible=0.1)


def test_a_model_without_a_tree_keeps_its_name():
    assert dt.get_spec("SARNegBin") == "SARNegBin"
    assert _search("SARNegBin", {"LM-WX": STRONG}) == "SARNegBin"


# ---------------------------------------------------------------------------
# What stays open
# ---------------------------------------------------------------------------


def _open(model, readings):
    terms = dt.read_tests({k: _test(*r) for k, r in readings.items()}, negligible=0.1)
    decision, path = dt.evaluate(dt.get_spec(model), terms)
    return decision, dt.still_open(model, decision, path, terms)


@pytest.mark.parametrize(
    "model, readings, decision, still_open",
    [
        ("OLS", {"LM-Lag": ZERO, "LM-Error": SMALL, "LM-WX": ZERO}, "OLS", {}),
        ("OLS", {"LM-Lag": VAGUE, "LM-Error": ZERO, "LM-WX": ZERO}, "OLS",
         {"lag": "LM-Lag"}),
        # The robust reading replaces the plain one where the path consulted it.
        ("OLS", {"LM-Lag": STRONG, "LM-Error": STRONG, "LM-WX": ZERO,
                 "Robust-LM-Lag": ZERO, "Robust-LM-Error": STRONG}, "SEM", {}),
        ("OLS", {"LM-Lag": STRONG, "LM-Error": STRONG, "LM-WX": ZERO,
                 "Robust-LM-Lag": VAGUE, "Robust-LM-Error": STRONG}, "SEM",
         {"lag": "Robust-LM-Lag"}),
        # The SDM has no error process, so the one it leaves out stays open.
        ("SDM", {"LM-Error-SDM": STRONG}, "SDM", {"error": "LM-Error-SDM"}),
        ("SAR", {"LM-WX": ZERO, "LM-Error": STRONG}, "SDM", {"error": "LM-Error"}),
    ],
)  # fmt: skip
def test_still_open_names_what_the_model_leaves_out(
    model, readings, decision, still_open
):
    assert _open(model, readings) == (decision, still_open)


# ---------------------------------------------------------------------------
# Formats
# ---------------------------------------------------------------------------

_SAR_READINGS = {"LM-Lag": STRONG, "LM-Error": VAGUE, "LM-WX": ZERO}


def test_table_has_a_row_per_coefficient():
    table = _search("OLS", _SAR_READINGS, fmt="table")
    assert list(table.columns) == ["size", "lower", "upper", "p_value", "verdict"]
    assert table.index.names == ["test", "coefficient"]
    assert table["verdict"].tolist() == ["present", "undetermined", "negligible"]


def test_ascii_marks_the_path_and_the_open_terms():
    text = _search("OLS", _SAR_READINGS, fmt="ascii")
    chosen = [line for line in text.splitlines() if "← SELECTED" in line]
    assert len(chosen) == 1 and "[SAR]" in chosen[0]
    assert "LM-Lag *  0.30 [0.20, 0.40]" in text
    assert text.splitlines()[-1] == (
        "Still open, error: 0.15 [-0.05, 0.35], undetermined"
    )
    # Every branch is drawn in full, whether or not the path took it.
    assert text.count("LM-WX") >= 3 and "[SDEM]" in text


def test_graphviz_draws_the_tree():
    graphviz = pytest.importorskip("graphviz")
    graph = _search("OLS", _SAR_READINGS, fmt="graphviz")
    assert isinstance(graph, graphviz.Digraph)
    assert "0.30 [0.20, 0.40]" in graph.source
    assert "Still open, error" in graph.source


def test_graphviz_falls_back_to_ascii(monkeypatch):
    monkeypatch.setattr(dt, "graphviz_available", lambda: False)
    with pytest.warns(UserWarning, match="graphviz package is not installed"):
        text = _search("OLS", _SAR_READINGS, fmt="graphviz")
    assert "← SELECTED" in text


def test_unknown_format_raises():
    with pytest.raises(ValueError, match="unknown format"):
        _search("OLS", _SAR_READINGS, fmt="bogus")


def test_unknown_node_kind_raises():
    tree = dt.TreeNode("bad", ("x",), "A", "B")
    terms = dt.read_tests({"LM-Lag": _test(*STRONG)}, negligible=0.1)
    with pytest.raises(KeyError):
        dt.evaluate(tree, terms)
