r"""The unrestricted flow log-determinant from one AAA fit to ``log|I − μW|``.

The filter ``A = I_N − ρ_d(I⊗W) − ρ_o(W⊗I) − ρ_w(W⊗W)`` acts on ``N = n²`` pairs,
but ``log|A|`` is a functional of the single-``W`` function ``ℓ(μ) = log|I − μW|``.
With ``λ`` the eigenvalues of ``W``,

.. math::

    \log|A| = \sum_i \bigl[n \log(1 - \rho_o \lambda_i) + \ell(\mu(\lambda_i))\bigr],
    \qquad \mu(\lambda) = \frac{\rho_d + \rho_w \lambda}{1 - \rho_o \lambda}.

Give ``ℓ`` the rational form AAA finds for it, in partial fractions ``ℓ(μ) ≈
Σ_k c_k [1/(μ − p_k) + 1/p_k]``, which is 0 at 0 as ``ℓ`` is.  The sum over ``i``
then needs only ``ℓ`` and ``ℓ'`` at points where the same form supplies them, and no
eigenvalue remains:

.. math::

    \log|A| = n\,\ell(\rho_d) + n\,\ell(\rho_o) - \kappa \sum_{k,m}
        \frac{c_k c_m}{(p_k p_m - \rho_o p_k - \rho_d p_m - \rho_w)^2},
    \qquad \kappa = \rho_w + \rho_d \rho_o .

``κ = 0`` is the separable filter.  The setup is :data:`N_NODES` sparse
factorizations of ``I − μW``, by Cholesky for an undirected ``W`` and LU for a
directed one, each with its symbolic analysis reused.  An evaluation is
arithmetic on about eighteen poles, whatever ``n`` is.

An error in ``log|A|`` moves an estimate by its slope times the posterior variance.
Against ``W``'s eigenvalues, on 47 contiguity, distance-band, nearest-neighbor,
travel-time and migration graphs of 25 to 400 units (2026-12-26), it moved none by
more than 1e-6 posterior sd in the interior of the stable region, 0.01 sd within
0.05 of the region's edge, and 0.7 sd at the last 0.001.  The nodes lie on the real
axis, so the fit is worst for a directed ``W`` whose eigenvalues lie far from it: up
to 0.6 sd within 0.05 of the edge for two random links a unit, or a directed ring.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ._aaa import AAAContext, CholAAAContext, _aaa_algorithm, aaa_poles

__all__ = ["FlowAAALogdet", "real_spectrum_bounds"]

#: Factorizations per fit.  The posterior sd of a flow parameter falls as ``1/n``
#: where one ``W``'s falls as ``1/√n``, so a flow needs more than the single-``W``
#: count (:func:`~._aaa._adaptive_n_coarse`).
N_NODES = 48

#: How near the last nodes come to the singularities of ``ℓ``, relative to the
#: distance between the two.
_EDGE = 1e-4


def real_spectrum_bounds(W) -> tuple[float, float]:
    """``(λ_min, λ_max)``: the extreme real parts of ``W``'s eigenvalues.

    ``eigsh`` assumes a symmetric matrix and misreads a row-standardized
    ``W``, which is not one: it put λ_max at 1.0101 on a 6 × 6 rook grid,
    where it is exactly 1, and λ_min at −0.61 on a 4-nearest-neighbor graph,
    where it is −0.56.  Small ``W`` is decomposed densely; larger ``W`` goes to
    ARPACK's non-symmetric driver, and if that does not converge, to the
    Gershgorin bound ``±max_i Σ_j |W_ij|``, which is valid but loose.
    """
    W = sp.csc_matrix(W, dtype=np.float64)
    if W.shape[0] <= 256:
        real = np.linalg.eigvals(W.toarray()).real
        return float(real.min()), float(real.max())
    # A fixed start keeps the bounds, and so a fit's draws, reproducible.
    v0 = np.random.default_rng(0).standard_normal(W.shape[0])
    try:
        hi = sp.linalg.eigs(W, k=1, which="LR", v0=v0, return_eigenvectors=False)
        lo = sp.linalg.eigs(W, k=1, which="SR", v0=v0, return_eigenvectors=False)
    except sp.linalg.ArpackNoConvergence:
        radius = float(abs(W).sum(axis=1).max())
        return -radius, radius
    return float(lo.real[0]), float(hi.real[0])


def spectral_interval(W) -> tuple[float, float]:
    """The ``lo < 0 < hi`` a fit takes for ``W``'s spectrum: :func:`real_spectrum_bounds`,
    held off 0.

    Every eigenvalue of a ``W`` without cycles is 0, and what is fit is a polynomial in
    ``μ``, which grows without bound.  The largest row sum, which no eigenvalue of any
    ``W`` exceeds, then stands in for ``λ_max``, and its negative for ``λ_min``.
    """
    size = float(abs(W).sum(axis=1).max()) or 1.0
    components = sp.csgraph.connected_components(W, connection="strong")[0]
    if components == W.shape[0] and not W.diagonal().any():
        return -size, size
    lo, hi = real_spectrum_bounds(W)
    return min(lo, -1e-6 * size), max(hi, 1e-6 * size)


def stable_nodes(lo: float, hi: float, count: int = N_NODES) -> np.ndarray:
    """``count`` Chebyshev points in ``t``, where ``μ = 2t / (λ_max − λ_min + t(λ_max + λ_min))``.

    The map sends ``t = ±1`` to the nearest singularities on the real axis of
    ``log|I − μW|`` and ``(I − μW)⁻¹``, ``1/λ_max`` and ``1/λ_min``, and ``t = 0``
    to ``μ = 0``, so the nodes crowd toward both ends however far apart they lie.
    """
    k = np.arange(1, count + 1)
    t = np.cos((2 * k - 1) * np.pi / (2 * count))
    t *= (1.0 - _EDGE) / t[0]
    return 2.0 * t / (hi - lo + t * (hi + lo))


def outside_stable(poles, lo: float, hi: float) -> bool:
    """Whether every pole lies where those functions can have one: off the real
    interval ``(1/λ_min, 1/λ_max)`` and outside the disk of radius ``1/ρ(W)``.

    A directed ring's poles lie on that circle, so a pole off the real axis may fall
    a tenth of the radius inside it.
    """
    slack = 1.0 - 1e-9
    disk = np.abs(poles) < 0.9 / max(hi, -lo)
    real = np.abs(poles.imag) < 1e-12 * np.abs(poles)
    interval = (poles.real > slack / lo) & (poles.real < slack / hi)
    return not (disk | (real & interval)).any()


class FlowAAALogdet:
    """``log|A(ρ)|`` and its gradient for the unrestricted flow filter.

    Parameters
    ----------
    W : sparse matrix or array
        The ``n × n`` spatial weights.
    decomp : {"auto", "chol", "lu"}, default "auto"
        What factors ``I − μW``.  ``"auto"`` takes Cholesky where ``W`` is
        undirected and LU where it is directed.

    Calling the instance with ``(rho_d, rho_o, rho_w)`` returns ``(value, grad)``
    with ``grad`` ordered ``(d, o, w)``, the contract of
    :class:`~neighbayes.samplers.flow._gaussian.SARFlowTarget`.  Where the
    filter is unstable it raises ``ValueError``.
    """

    def __init__(self, W, decomp: str = "auto"):
        from ._config import logdet_key

        W = sp.csr_matrix(W, dtype=np.float64)
        self.n = W.shape[0]
        key = logdet_key("aaa", decomp, W=W)
        self.lo, self.hi = spectral_interval(W)
        # The contexts expect a spectrum that ends at 1.
        context = (CholAAAContext if key == "chol_aaa" else AAAContext)(W / self.hi)
        nodes = stable_nodes(self.lo, self.hi)
        values = np.array([context.logdet_at(self.hi * m) for m in nodes]) / self.n
        support, at_support, w = _aaa_algorithm(
            nodes, values, admissible=lambda p: outside_stable(p, self.lo, self.hi)
        )
        p = aaa_poles(support, w).astype(complex)
        # The residue at a pole of the barycentric form N/D is N/D'.
        gap = p[:, None] - support
        self._poles = p
        self._residues = -(w * at_support / gap).sum(1) / (w / gap**2).sum(1)
        self._constant = (self._residues / p).sum()

    def __call__(self, rho_d, rho_o, rho_w):
        value, grad, stable = self.evaluate(float(rho_d), float(rho_o), float(rho_w))
        if not stable:
            raise ValueError("flow parameters outside the stability region of W")
        return float(value), grad

    def evaluate(self, d, o, w, xp=np):
        """``(value, grad, stable)`` at ``ρ = (d, o, w)``, the first two meaningless
        where ``stable`` is false (``xp`` is ``numpy`` or ``jax.numpy``)."""
        ends = (self.lo, self.hi)
        margins = [1.0 - o * a - (d + w * a) * b for a in ends for b in ends]
        stable = xp.array(margins).min() > 0.0
        p, c = self._poles, self._residues
        at_d, at_o = c / (d - p), c / (o - p)
        slope_d, slope_o = -(at_d / (d - p)).sum(), -(at_o / (o - p)).sum()
        # Σ_km c_k c_m R², and half its derivatives in (d, o, w).
        R = 1.0 / (p[:, None] * (p - o) - d * p - w)
        R2 = R * R
        R3 = R2 * R
        S = c @ R2 @ c
        S_d = c @ R3 @ (c * p)
        S_o = (c * p) @ R3 @ c
        S_w = c @ R3 @ c
        kappa = w + d * o
        value = 2.0 * self._constant + at_d.sum() + at_o.sum() - kappa * S
        grad = xp.array(
            [
                slope_d - o * S - 2.0 * kappa * S_d,
                slope_o - d * S - 2.0 * kappa * S_o,
                -S - 2.0 * kappa * S_w,
            ]
        )
        return self.n**2 * value.real, self.n**2 * grad.real, stable
