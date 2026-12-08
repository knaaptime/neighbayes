"""Bayesian LM test functions

The suite implements the tests of :cite:t:`knaap2026BayesianLagrangemultiplier`,
which builds on the construction of :cite:t:`dogan2021BayesianRobust` for
spatial cross-sections, panels and flows.  It departs from that paper twice:
the score at each draw is orthogonalized to the parameters the null estimates,
where the paper uses the raw score, and the p-value is that of the test at the
posterior-mean parameters, where the paper's is that of the posterior mean of
the per-draw statistic
(:class:`~neighbayes.diagnostics.lmtests.core.BayesianLMTestResult`).  The
posterior mean is where Doğan et al. evaluate the score.

- :mod:`neighbayes.diagnostics.lmtests.core` — shared helpers
  (:class:`BayesianLMTestResult`, ``_compute_residuals``, ``_lm_scalar``, etc.)
- :mod:`neighbayes.diagnostics.lmtests.cross_sectional` — cross-sectional tests
  (OLS-null, SAR-null, SLX-null, SDM-null, SDEM-null)
- :mod:`neighbayes.diagnostics.lmtests.panel` — panel tests
  (pooled/FE/RE variants)
- :mod:`neighbayes.diagnostics.lmtests.flow` — flow-of-flows tests
  (destination/origin/network/intra)

All public test functions are re-exported from this package root.

Symbols are loaded lazily via ``lazy_loader`` (SPEC 1).
"""

import lazy_loader as _lazy

__getattr__, __dir__, __all__ = _lazy.attach_stub(__name__, __file__)
