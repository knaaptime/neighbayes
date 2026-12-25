r"""``log|I − ρW|`` as a function of ρ, in the four forms the package fits.

Every log-determinant method ends in one of four sets of arrays: the
eigenvalues of ``W``, the coefficients of a Chebyshev series, the support
points of a barycentric rational, or the pieces of a cubic spline.  Each class
here holds one of them and evaluates it for every consumer:

==================  =====================================================
``value(ρ)``        a float, for the NumPy samplers' slice steps
``values(ρ)``       an array of draws, for pointwise log-likelihoods
``gradient(ρ)``     :math:`d/dρ \log|I − ρW| = −tr(W(I − ρW)^{-1})` at an
                    array of draws, for impacts and LM tests
``symbolic(ρ)``     a PyTensor expression, for ``pm.Potential``
``jax_params()``    the arrays, for :func:`jax_evaluator` in a compiled sweep
==================  =====================================================

:func:`neighbayes.logdet.fit_logdet` builds one from ``W`` and a method.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from ._clenshaw import clenshaw, clenshaw_derivative

#: Draws evaluated at once against the eigenvalues, which bounds the temporary.
_EIGEN_CHUNK = 1024


@dataclass(frozen=True, eq=False, kw_only=True)
class Logdet:
    """``T · log|I − ρW|``; subclasses supply the arrays and evaluate one period.

    ``T`` counts the independent copies of ``W`` the determinant is taken over:
    the periods of a panel, or the ``n`` blocks of a flow filter's Kronecker
    factor.  :attr:`kind` names the form for :func:`jax_evaluator`.
    """

    T: int = 1

    kind: ClassVar[str]

    def repeated(self, T: int) -> "Logdet":
        """The same fit counted ``T`` times: ``log|I − ρ(I_T ⊗ W)|``."""
        return replace(self, T=int(T))

    def value(self, rho: float) -> float:
        """The log-determinant at one ρ, as a Python float."""
        return self.T * float(self._value(float(rho)))

    def values(self, rho) -> np.ndarray:
        """The log-determinant at each of a 1-D array of ρ."""
        return self.T * self._values(np.asarray(rho, dtype=np.float64))

    def gradient(self, rho) -> np.ndarray:
        """``d/dρ`` at each of a 1-D array of ρ."""
        return self.T * self._gradient(np.asarray(rho, dtype=np.float64))

    def symbolic(self, rho):
        """The log-determinant as a PyTensor expression in ``rho``."""
        return self.T * self._symbolic(rho)

    def jax_params(self, capacity: int | None = None) -> tuple:
        """The arrays as JAX values, without ``T``, which :func:`jax_evaluator` takes.

        ``capacity`` pads them to a fixed length, so a fit with fewer terms can
        replace this one in a compiled sweep.  The padding evaluates to nothing.
        """
        from .._jax_dispatch import ensure_x64

        ensure_x64()
        import jax.numpy as jnp

        return tuple(
            jnp.asarray(a, dtype=jnp.float64) for a in self._jax_arrays(capacity)
        )


def _padded(a: np.ndarray, capacity: int | None, fill: float = 0.0) -> np.ndarray:
    """``a`` extended to ``capacity`` entries with ``fill``."""
    if capacity is None:
        return a
    if len(a) > capacity:
        raise ValueError(
            f"The fit has {len(a)} terms but the parameter capacity is {capacity}."
        )
    return np.concatenate([a, np.full(capacity - len(a), fill)])


@dataclass(frozen=True, eq=False)
class EigenvalueLogdet(Logdet):
    """Exact, from the eigenvalues of ``W``: ``Σ log|1 − ρλ_i|``.

    A directed ``W`` has complex eigenvalues, whose imaginary parts matter.
    """

    eigs: np.ndarray

    kind = "eig"

    def __post_init__(self):
        object.__setattr__(self, "eigs", np.asarray(self.eigs, dtype=np.complex128))

    def _by_chunk(self, rho, f) -> np.ndarray:
        parts = [
            f(rho[i : i + _EIGEN_CHUNK, None]) for i in range(0, len(rho), _EIGEN_CHUNK)
        ]
        return np.concatenate(parts) if parts else np.empty(0)

    def _value(self, rho):
        return np.sum(np.log(np.abs(1.0 - rho * self.eigs)))

    def _values(self, rho):
        return self._by_chunk(
            rho, lambda r: np.log(np.abs(1.0 - r * self.eigs)).sum(axis=1)
        )

    def _gradient(self, rho):
        return self._by_chunk(
            rho, lambda r: -(self.eigs / (1.0 - r * self.eigs)).sum(axis=1).real
        )

    def _symbolic(self, rho):
        # |1 − ρλ|² in real arithmetic: PyTensor has no gradient of a complex abs.
        import pytensor.tensor as pt

        square = (1.0 - rho * self.eigs.real) ** 2 + (rho * self.eigs.imag) ** 2
        return 0.5 * pt.sum(pt.log(pt.maximum(square, 1e-300)))

    def _jax_arrays(self, capacity):
        return self.eigs.real, self.eigs.imag

    @staticmethod
    def jax_value(params, rho):
        import jax.numpy as jnp

        re, im = params
        return 0.5 * jnp.sum(jnp.log((1.0 - rho * re) ** 2 + (rho * im) ** 2))


@dataclass(frozen=True, eq=False)
class ChebyshevLogdet(Logdet):
    """A Chebyshev series in ρ on ``[rho_min, rho_max]``, valid only there.

    ``err_est`` estimates the truncation error from the coefficients' tail
    (:func:`._chebyshev.cheb_tail_error`), ``nan`` when it was not computed.
    """

    coeffs: np.ndarray
    rho_min: float
    rho_max: float
    err_est: float = float("nan")

    kind = "cheb"

    @property
    def order(self) -> int:
        """The number of terms."""
        return len(self.coeffs)

    @functools.cached_property
    def _terms(self) -> list[float]:
        # Python floats: the scalar recurrence runs several times faster on them.
        return np.asarray(self.coeffs).tolist()

    def _x(self, rho):
        """ρ mapped from the interval to ``[−1, 1]``."""
        return (2.0 * rho - self.rho_max - self.rho_min) / (self.rho_max - self.rho_min)

    def _value(self, rho):
        return clenshaw(self._terms, self._x(rho))

    _values = _value

    def _gradient(self, rho):
        slope = 2.0 / (self.rho_max - self.rho_min)
        return slope * clenshaw_derivative(self._terms, self._x(rho))

    def _symbolic(self, rho):
        """``Σ c_k cos(k arccos x)``, one product where the recurrence is a term each.

        PyTensor's rewrites of the unrolled recurrence and its gradient did not
        finish in 100 s at 53 terms.
        """
        import pytensor.tensor as pt

        k = np.arange(self.order)
        return pt.dot(self.coeffs, pt.cos(k * pt.arccos(self._x(rho))))

    def _jax_arrays(self, capacity):
        return _padded(self.coeffs, capacity), self.rho_min, self.rho_max

    @staticmethod
    def jax_value(params, rho):
        """The recurrence as a compiled loop, with the coefficients traced.

        Unrolled, it would compile about 2 s slower in a Gibbs step at 117
        terms, for the same time per draw.  Trailing zeros leave the recurrence
        at its starting values, so padding the coefficients is exact.
        """
        import jax
        import jax.numpy as jnp

        coeffs, lo, hi = params
        x = (2.0 * rho - hi - lo) / (hi - lo)
        zero = jnp.zeros_like(x)

        m = coeffs.shape[0]

        def step(i, b):
            b1, b2 = b
            return 2.0 * x * b1 - b2 + coeffs[m - i], b1

        b1, b2 = jax.lax.fori_loop(1, m, step, (zero, zero))
        return coeffs[0] + x * b1 - b2


@dataclass(frozen=True, eq=False)
class RationalLogdet(Logdet):
    """The rational interpolant AAA fits, in barycentric form.

    With ``a_j = w_j / (ρ − z_j)`` over the support points ``z_j``, the value is
    ``Σ a_j f_j / Σ a_j``.  At a support point both sums divide by zero and the
    value is ``f_j``; ``value``, ``values`` and ``gradient`` take that limit.
    """

    support_points: np.ndarray
    support_values: np.ndarray
    weights: np.ndarray
    rho_min: float
    rho_max: float

    kind = "aaa"
    #: AAA reports no estimate of its own error.
    err_est: ClassVar[float] = float("nan")

    @property
    def order(self) -> int:
        """The number of support points."""
        return len(self.support_points)

    def _value(self, rho):
        diff = rho - self.support_points
        if not diff.all():
            return self.support_values[diff == 0.0][0]
        a = self.weights / diff
        return a @ self.support_values / a.sum()

    def _values(self, rho):
        diff = rho[:, None] - self.support_points
        at_point = diff == 0.0
        a = self.weights / np.where(at_point, 1.0, diff)
        a = np.where(at_point.any(axis=1, keepdims=True), at_point, a)
        return a @ self.support_values / a.sum(axis=1)

    def _gradient(self, rho):
        # Schneider and Werner (1986): the value's formula, applied to the
        # divided differences r[ρ, z_j].
        diff = rho[:, None] - self.support_points
        at_point = diff == 0.0
        diff = np.where(at_point, 1.0, diff)
        slopes = (self._values(rho)[:, None] - self.support_values) / diff
        a = self.weights / diff
        out = (a * slopes).sum(axis=1) / a.sum(axis=1)
        for i, j in np.argwhere(at_point):
            others = ~at_point[i]
            out[i] = -(self.weights[others] @ slopes[i, others]) / self.weights[j]
        return out

    def _symbolic(self, rho):
        import pytensor.tensor as pt

        a = self.weights / (rho - self.support_points)
        return pt.sum(a * self.support_values) / pt.sum(a)

    def _jax_arrays(self, capacity):
        # A padded point has no weight and lies far outside the interval, so it
        # adds nothing to either sum and never divides by zero.
        return (
            _padded(self.support_points, capacity, fill=1e6),
            _padded(self.support_values, capacity),
            _padded(self.weights, capacity),
        )

    @staticmethod
    def jax_value(params, rho):
        import jax.numpy as jnp

        points, values, weights = params
        a = weights / (rho - points)
        return jnp.sum(a * values) / jnp.sum(a)


@dataclass(frozen=True, eq=False)
class SplineLogdet(Logdet):
    """A SciPy cubic spline, held at its end values outside the grid.

    It has no PyTensor form, so NUTS cannot use it.
    """

    spline: object

    kind = "spline"

    @property
    def rho_min(self) -> float:
        return float(self.spline.x[0])

    @property
    def rho_max(self) -> float:
        return float(self.spline.x[-1])

    def _value(self, rho):
        return self.spline(min(max(rho, self.rho_min), self.rho_max))

    def _values(self, rho):
        return self.spline(np.clip(rho, self.rho_min, self.rho_max))

    def _gradient(self, rho):
        return self.spline(np.clip(rho, self.rho_min, self.rho_max), 1)

    def _symbolic(self, rho):
        raise ValueError(
            "logdet_method='spline' has no PyTensor form; use the Gibbs sampler, "
            "or another log-determinant method."
        )

    def _jax_arrays(self, capacity):
        return self.spline.x, self.spline.c

    @staticmethod
    def jax_value(params, rho):
        import jax.numpy as jnp

        breaks, c = params
        r = jnp.clip(rho, breaks[0], breaks[-1])
        i = jnp.searchsorted(breaks, r, side="right") - 1
        i = jnp.clip(i, 0, breaks.shape[0] - 2)
        dx = r - breaks[i]
        return ((c[0, i] * dx + c[1, i]) * dx + c[2, i]) * dx + c[3, i]


_BY_KIND = {
    cls.kind: cls
    for cls in (EigenvalueLogdet, ChebyshevLogdet, RationalLogdet, SplineLogdet)
}


@functools.lru_cache(maxsize=None)
def jax_evaluator(kind: str, T: int = 1):
    """``(rho, params) -> T·log|I − ρW|`` for a :attr:`Logdet.kind` and its ``jax_params()``.

    The arrays are an argument, so a sweep compiled around this function serves
    every fit of the same shape, and a refit partway through a run changes only
    values.  Cached, so equal arguments return the same function and the sweep's
    compiled program is found again.
    """
    value = _BY_KIND[kind].jax_value

    def evaluate(rho, params):
        return T * value(params, rho)

    return evaluate
