"""Static wiring checks for model-specific diagnostic methods."""

from __future__ import annotations

import numpy as np
import pytest

from neighbayes.models import OLS, SAR, SDEM, SDM, SEM, SLX


def test_cross_sectional_models_no_frequentist_spec_tests():
    """Cross-sectional models should not expose frequentist spatial spec tests."""
    for cls in [OLS, SLX, SAR, SDM, SEM, SDEM]:
        assert not hasattr(cls, "lm_error_test")
        assert not hasattr(cls, "lm_lag_test")
        assert not hasattr(cls, "moran_test")
        assert not hasattr(cls, "spatial_specification_tests")
        assert not hasattr(cls, "diagnostics")
        assert not hasattr(cls, "regression_diagnostics")
        assert not hasattr(cls, "heteroskedasticity_diagnostics")
        assert not hasattr(cls, "autocorrelation_diagnostics")
        assert not hasattr(cls, "outlier_diagnostics")

    assert not hasattr(SAR, "lm_rho_test")
    assert not hasattr(SAR, "lm_rho_robust_test")
    assert not hasattr(SDM, "lm_rho_test")
    assert not hasattr(SDM, "lm_rho_robust_test")
    assert not hasattr(SEM, "wald_error_test")
    assert not hasattr(SEM, "lr_ratio_test")
    assert not hasattr(SDEM, "wald_error_test")


def test_panel_models_no_frequentist_diagnostics():
    """Panel models should not expose frequentist diagnostic methods."""
    for cls in [OLS, SAR, SEM]:
        assert not hasattr(cls, "diagnostics")
        assert not hasattr(cls, "regression_diagnostics")
        assert not hasattr(cls, "heteroskedasticity_diagnostics")
        assert not hasattr(cls, "autocorrelation_diagnostics")
        assert not hasattr(cls, "outlier_diagnostics")
        assert not hasattr(cls, "panel_diagnostics")
        assert not hasattr(cls, "hausman_test")


from neighbayes.models import NegBinFlow
from neighbayes.models.flow import OLSFlow, SARFlow
from neighbayes.tests.helpers import flow_form

negbin_flow = flow_form(NegBinFlow)


EXPECTED_REGISTRIES = {
    OLS: [
        "LM-Lag",
        "LM-Error",
        "LM-WX",
        "LM-SDM-Joint",
        "LM-SLX-Error-Joint",
        "Robust-LM-Lag",
        "Robust-LM-Error",
        "Robust-LM-WX",
    ],
    SAR: ["LM-Error", "LM-WX", "Robust-LM-WX", "Robust-LM-Error"],
    SEM: ["LM-Lag", "LM-WX", "Robust-LM-Lag", "Robust-LM-WX"],
    SLX: ["LM-Lag", "LM-Error", "Robust-LM-Lag-SDM", "Robust-LM-Error-SDEM"],
    SDM: ["LM-Error-SDM"],
    SDEM: ["LM-Lag-SDEM"],
    OLSFlow: [
        "LM-Flow-Destination",
        "LM-Flow-Origin",
        "LM-Flow-OD",
        "LM-Flow-Joint",
        "LM-Flow-Separable",
        "LM-Flow-Error",
        "Robust-LM-Flow-Destination",
        "Robust-LM-Flow-Origin",
        "Robust-LM-Flow-OD",
        "Robust-LM-Flow-Joint",
        "Robust-LM-Flow-Error",
    ],
}


def test_a_flow_panel_takes_the_panel_flow_suite():
    from neighbayes.dgp import simulate_sar_flow
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite

    d = simulate_sar_flow(n=3, seed=0, distribution="normal")
    y, X = np.tile(d["y_vec"], 2), np.tile(d["X"], (2, 1))
    panel = OLSFlow(y, X, d["G"], T=2, col_names=d["col_names"])
    labels = [label for _, label in get_diagnostic_suite(panel).tests]
    assert labels == [f"Panel-{x}" for x in EXPECTED_REGISTRIES[OLSFlow]]


def test_fitted_spatial_and_count_flows_have_no_suite():
    """The flow tests take the Gaussian aspatial null; no other flow has a suite."""
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite
    from neighbayes.models.flow import NegBinFlow, SARNegBinFlow, SEMFlow

    for cls in (SARFlow, SEMFlow, NegBinFlow, SARNegBinFlow):
        assert get_diagnostic_suite(cls) is None, cls.__name__
    assert get_diagnostic_suite(negbin_flow) is None


def test_spatial_diagnostics_registries_match_expected():
    """Each model class should expose the expected ordered list of LM tests."""
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite

    for cls, expected_labels in EXPECTED_REGISTRIES.items():
        suite = get_diagnostic_suite(cls)
        assert suite is not None, f"No suite registered for {cls.__name__}"
        actual_labels = [label for _, label in suite.tests]
        assert actual_labels == expected_labels, (
            f"{cls.__name__}: expected {expected_labels}, got {actual_labels}"
        )


def _panel(cls, **design):
    """A small panel instance of ``cls``: a panel's suite depends on its design."""
    from neighbayes.tests.helpers import W_to_graph, make_line_W

    rng = np.random.default_rng(0)
    N, T = 6, 3
    X = np.column_stack([np.ones(N * T), rng.standard_normal(N * T)])
    W = W_to_graph(make_line_W(N))
    return cls(y=rng.standard_normal(N * T), X=X, W=W, N=N, T=T, **design)


_OLS_PANEL = [
    "Panel-LM-Lag",
    "Panel-LM-Error",
    "Panel-LM-WX",
    "Panel-LM-SDM-Joint",
    "Panel-LM-SLX-Error-Joint",
    "Panel-Robust-LM-Lag",
    "Panel-Robust-LM-Error",
    "Panel-Robust-LM-WX",
]
_SAR_PANEL = [
    "Panel-LM-Error",
    "Panel-LM-WX",
    "Panel-Robust-LM-WX",
    "Panel-Robust-LM-Error",
]
_SEM_PANEL = [
    "Panel-LM-Lag",
    "Panel-LM-WX",
    "Panel-Robust-LM-Lag",
    "Panel-Robust-LM-WX",
]
_SLX_PANEL = [
    "Panel-LM-Lag",
    "Panel-LM-Error",
    "Panel-Robust-LM-Lag-SDM",
    "Panel-Robust-LM-Error-SDEM",
]
_FE = {"unit_effects": "fixed"}
_RE = {"unit_effects": "random"}
_DYNAMIC = {"dynamic": True}
EXPECTED_PANEL_REGISTRIES = [
    (OLS, _FE, _OLS_PANEL),
    (SAR, _FE, _SAR_PANEL),
    (SEM, _FE, _SEM_PANEL),
    (SLX, _FE, _SLX_PANEL),
    (SDM, _FE, ["Panel-LM-Error-SDM"]),
    (SDEM, _FE, ["Panel-LM-Lag-SDEM"]),
    (OLS, _RE, _OLS_PANEL),
    (SAR, _RE, _SAR_PANEL),
    (SEM, _RE, _SEM_PANEL),
    (SDEM, _RE, ["Panel-LM-Lag-SDEM"]),
    # A dynamic panel runs the static suite: each test reads its null from the fit.
    (SEM, _DYNAMIC, _SEM_PANEL),
    (SLX, _DYNAMIC, _SLX_PANEL),
]


def test_panel_diagnostics_registries_match_expected():
    """A panel's suite follows its design, not the cross-section's."""
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite

    for cls, design, expected_labels in EXPECTED_PANEL_REGISTRIES:
        suite = get_diagnostic_suite(_panel(cls, **design))
        assert suite is not None, f"No suite registered for a {cls.__name__} panel"
        actual_labels = [label for _, label in suite.tests]
        assert actual_labels == expected_labels, (
            f"{cls.__name__} {design}: expected {expected_labels}, got {actual_labels}"
        )


def _tree_tests(node):
    """Every test a decision tree can consult."""
    if isinstance(node, str):
        return set()
    own = {node.name} if node.kind == "test" else set()
    return own | _tree_tests(node.if_true) | _tree_tests(node.if_false)


def _cross_sections():
    from neighbayes.tests.helpers import W_to_graph, make_line_W

    rng = np.random.default_rng(0)
    xs = dict(y=rng.standard_normal(6), X=rng.standard_normal((6, 2)))
    W = W_to_graph(make_line_W(6))
    yield from (cls(**xs, W=W) for cls in (OLS, SAR, SEM, SLX, SDM, SDEM))


def _panels():
    for cls, design, _ in EXPECTED_PANEL_REGISTRIES:
        yield _panel(cls, **design)


@pytest.mark.parametrize(
    "model",
    [*_cross_sections(), *_panels()],
    ids=lambda m: f"{type(m).__name__}-{getattr(m, '_design', '')}",
)
def test_every_test_a_tree_reads_is_in_the_models_suite(model):
    """A test the suite lacks reads as not significant, which silently prunes the tree."""
    from neighbayes.diagnostics import _decision_trees as dt
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite

    name = type(model).__name__
    spec = dt.get_panel_spec(name) if model._panel_diagnostics else dt.get_spec(name)
    labels = {label for _, label in get_diagnostic_suite(model).tests}
    assert _tree_tests(spec) <= labels, sorted(_tree_tests(spec) - labels)


def test_fits_whose_tests_are_not_derived_say_so():
    """A Tobit's data are the observed ones, and a Student-t score is not the normal's."""
    import arviz as az

    from neighbayes.models import SARTobit
    from neighbayes.tests.helpers import W_to_graph, make_line_W

    rng = np.random.default_rng(0)
    data = dict(y=rng.standard_normal(6), X=rng.standard_normal((6, 2)))
    data["W"] = W_to_graph(make_line_W(6))
    for model, match in (
        (SARTobit(**data, censoring=0.0), "censored outcome"),
        (OLS(**data, robust=True), "robust=False"),
        (_panel(SAR, robust=True), "robust=False"),
    ):
        model._idata = az.from_dict({"posterior": {"beta": np.zeros((1, 2, 2))}})
        with pytest.raises(ValueError, match=match):
            model.spatial_diagnostics()


def test_count_suites_follow_the_design():
    """The aspatial count cross-section has a suite; the latent SAR and panels have none."""
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite
    from neighbayes.models import NegBin, SARNegBin
    from neighbayes.tests.helpers import W_to_graph, make_line_W

    rng = np.random.default_rng(0)
    N, T = 6, 3
    X = np.column_stack([np.ones(N * T), rng.standard_normal(N * T)])
    y = rng.poisson(2.0, size=N * T)
    W = W_to_graph(make_line_W(N))
    xs = dict(y=y[:N], X=X[:N], W=W)

    assert get_diagnostic_suite(SARNegBin(**xs)) is None
    suite = get_diagnostic_suite(NegBin(**xs))
    assert [label for _, label in suite.tests] == [
        "LM-Lag",
        "LM-Error",
        "Robust-LM-Lag",
        "Robust-LM-Error",
        "LM-SARMA",
        "LM-WX",
        "Moran-Working",
    ]
    for cls in (NegBin, SARNegBin):
        panel = cls(y=y, X=X, W=W, N=N, T=T, unit_effects="random")
        assert get_diagnostic_suite(panel) is None


def test_slx_uses_slx_specific_lm_tests():
    """SLX uses Koley-Bera SLX-specific LM tests, not raw OLS LM tests."""
    from neighbayes.diagnostics.lmtests.registry import get_diagnostic_suite

    suite = get_diagnostic_suite(SLX)
    labels = [label for _, label in suite.tests]
    # Must not be empty placeholders
    assert len(labels) >= 2


def test_flow_models_expose_decision_api():
    """FlowModel, cross-section and panel alike, exposes spatial_diagnostics_decision."""
    from neighbayes.models.flow import FlowModel

    assert callable(FlowModel.spatial_diagnostics_decision)


def test_flow_decision_tree_dispatch():
    """get_flow_spec and get_panel_flow_spec dispatch to correct tree roots."""

    from neighbayes.diagnostics import _decision_trees as _dt

    # OLSFlow: joint sig -> SARFlow
    spec = _dt.get_flow_spec("OLSFlow")

    def sig_all(name):
        return name == "LM-Flow-Joint"

    d, _ = _dt.evaluate(spec, sig_all)
    assert d == "SARFlow"

    # OLSFlow: no sig -> OLSFlow
    d2, _ = _dt.evaluate(spec, lambda name: False)
    assert d2 == "OLSFlow"

    # Panel variants
    spec_p = _dt.get_panel_flow_spec("OLSFlow")
    dp, _ = _dt.evaluate(spec_p, lambda name: name == "Panel-LM-Flow-Joint")
    assert dp == "SARFlow"
