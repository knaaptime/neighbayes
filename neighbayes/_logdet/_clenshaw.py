"""Clenshaw's recurrence for a Chebyshev series and its derivative.

Both functions use only arithmetic on ``x``, so one definition serves a float
and a NumPy array.  :class:`._representations.ChebyshevLogdet` has the forms for
PyTensor (cosines) and JAX (a compiled loop over traced coefficients).
"""

from __future__ import annotations


def clenshaw(coeffs, x):
    """``Σ_j coeffs[j] T_j(x)``."""
    b1 = b2 = 0.0
    for c in coeffs[:0:-1]:
        b1, b2 = 2.0 * x * b1 - b2 + c, b1
    return coeffs[0] + x * b1 - b2


def clenshaw_derivative(coeffs, x):
    """``d/dx Σ_j coeffs[j] T_j(x)``: the recurrence of :func:`clenshaw`, differentiated."""
    b1 = b2 = d1 = d2 = 0.0 * x
    for c in coeffs[:0:-1]:
        b1, b2, d1, d2 = 2.0 * x * b1 - b2 + c, b1, 2.0 * (b1 + x * d1) - d2, d1
    return b1 + x * d1 - d2
