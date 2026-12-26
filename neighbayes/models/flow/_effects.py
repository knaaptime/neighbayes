r"""The LeSage effects of the flow models, from one rational fit to ``(I − μW)⁻¹``.

A flow model's effects are averages over the ``n² × n²`` inverse of its filter
(Thomas-Agnan and LeSage 2014, §83.5).  With ``Y`` the ``n × n`` flow array, origins
by destinations, the filter takes ``ρ_o WY + ρ_d YWᵀ + ρ_w WYWᵀ`` from it.  Its
inverse is therefore a function of ``W`` acting on each side, and on the eigenvalues
``a``, ``b`` of the two it is

.. math::

    g(a, b) = \frac{1}{1 - \rho_o a - \rho_d b - \rho_w ab} .

The effects shock unit ``j``'s column, row and cell of ``Y`` and sum the responses
over ``j``.  Every such sum is an inner product of the row sums, column sums and
diagonals of the two sides (:func:`_moment_mats`), so all that is needed of ``W`` is
how those three vectors of ``S(μ) = (I − μW)⁻¹`` depend on ``μ``.  AAA fits the three
together, and its fit is itself the resolvent of a matrix ``H`` of order 35 or so:

.. math::

    \begin{bmatrix} S(\mu)\mathbf 1 & S(\mu)^\top\mathbf 1 & \operatorname{diag} S(\mu)
    \end{bmatrix}^\top \approx C^\top (I - \mu H)^{-1} b .

``H`` therefore stands in for ``W``: a draw solves the flow filter of ``H``, and the
sums follow at any ``ρ`` where the filter is stable.  Splitting the fit into partial
fractions would stand its eigenvalues in for ``W``'s, but where ``W`` is directed and
has a repeated eigenvalue, as a tree of one-way links does, the fractions are huge and
cancel.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.linalg import schur

from ..._logdet._aaa import _aaa_algorithm
from ..._logdet._flow_aaa import outside_stable, spectral_interval, stable_nodes

#: Values of ``μ`` the fit interpolates.  At 48, the log-determinant's count, the
#: effects 0.001 from the edge of the stable region are off by up to 1e-2 of their size.
N_NODES = 64
#: Complex values, with a directed ``W``: half a circle, whose reflection is free.
N_COMPLEX = 32

EFFECT_KEYS = ("origin", "destination", "intraunit", "network", "total")


def _moment_mats(left, right) -> np.ndarray:
    """The twelve moment matrices of the flow effects, ``(12, a, b)``.

    ``left`` and ``right`` are ``(R, C, D)``, row sums, column sums and diagonals
    of the origin-side and destination-side operators, each ``(a, n)`` and
    ``(b, n)``.  With (shock, statistic) running over the shocks and statistics
    of :class:`FlowEffectSums`, the sum for that pair is ``Σ_ab Z_ab M_ab``.
    """
    Ra, Ca, Da = left
    Rb, Cb, Db = right
    ma, ta = Ra.sum(axis=1), Da.sum(axis=1)  # 1ᵀR, tr
    mb, tb = Rb.sum(axis=1), Db.sum(axis=1)
    # Statistics: total, intra, row j (origin = j, intra included), column j
    # (destination = j).
    return np.stack(
        [
            # destination shock 1·e_jᵀ: entry [o, d] = R[o] (W^q)_{dj}
            np.outer(ma, mb),
            Ra @ Db.T,
            Ra @ Cb.T,
            np.outer(ma, tb),
            # origin shock e_j·1ᵀ: entry [o, d] = (W^p)_{oj} R[d]
            np.outer(ma, mb),
            Da @ Rb.T,
            np.outer(ta, mb),
            Ca @ Rb.T,
            # intra shock e_j·e_jᵀ: entry [o, d] = (W^p)_{oj} (W^q)_{dj}
            Ca @ Cb.T,
            Da @ Db.T,
            Da @ Cb.T,
            Ca @ Db.T,
        ]
    )


class FlowEffectSums:
    r"""The masked response sums behind the effects, at any stable draw.

    Setup solves with ``I − μW`` at :data:`N_NODES` real values of ``μ``.  An
    undirected ``W`` has real eigenvalues, so its fit is never used at any other, and
    it takes the diagonal of the inverse from its Cholesky factor.  A directed ``W``
    needs all ``n`` columns of the inverse, and :data:`N_COMPLEX` complex values
    besides: a fit to the real axis alone multiplies rounding error by as much as
    1e12 away from it.  A draw then costs arithmetic on ``H``, whatever ``n`` is and
    however near the edge of the stable region it lies.

    Parameters
    ----------
    W : sparse matrix or array, shape (n, n)
    separable : bool, default False
        Every draw will have ``ρ_w = −ρ_d ρ_o``.  The filter's inverse is then the
        product of ``S(ρ_o)`` and ``S(ρ_d)``, and no complex ``μ`` is needed.
    """

    #: Draws evaluated together.
    _BLOCK = 1024

    def __init__(self, W, separable: bool = False):
        from ...samplers._utils._sparse_solve import (
            ResolventValues,
            _symmetrizing_diagonal,
            complex_resolvent_sums,
        )

        W = sp.csr_matrix(W, dtype=np.float64)
        n = self.n = W.shape[0]
        self.lo, self.hi = lo, hi = spectral_interval(W)
        nodes = stable_nodes(lo, hi, N_NODES)
        # The solvers expect a spectrum that ends at 1.
        values = ResolventValues(W / hi, row_sums=True, col_sums=True, diag=True)
        F = np.hstack(list(values(nodes * hi).values()))
        if not separable and _symmetrizing_diagonal(sp.csc_matrix(W)) is None:
            angles = np.pi * (np.arange(N_COMPLEX) + 0.5) / N_COMPLEX
            circle = 0.95 / max(hi, -lo) * np.exp(1j * angles)
            G = complex_resolvent_sums(W / hi, circle * hi).reshape(N_COMPLEX, -1)
            nodes = np.concatenate([nodes, circle, circle.conj()])
            F = np.vstack([F, G, G.conj()])
        # The simple poles at 1/λ_max and 1/λ_min are known, and swamp the rest near
        # them: AAA sees h·F, where h has both as roots.
        h = (1.0 - nodes * lo) * (1.0 - nodes * hi)
        # It needs the span of the 3n functions over the nodes, not all of them.
        U, s, _ = np.linalg.svd(h[:, None] * F, full_matrices=False)
        keep = s > 1e-15 * s[0]
        z, _, w = _aaa_algorithm(
            nodes,
            U[:, keep] * (s[keep] / s[0]),
            admissible=lambda p: outside_stable(p, lo, hi),
        )
        at = np.abs(nodes[:, None] - z).argmin(axis=0)
        H, b, C = _small_filter(z, w, h[at], F[at], lo, hi)
        # Schur form solves the K² × K² filter of H by substitution.
        self._T, Q = schur(H, output="complex")
        self._b = Q.conj().T @ b
        sides = np.split(Q.T @ C, 3, axis=1)
        self._mats = _moment_mats(sides, sides) / n**2

    def __call__(self, rho_d, rho_o, rho_w) -> np.ndarray:
        """``(G, 3, 4)``, each sum divided by ``N = n²``.

        Axis 1 is the shock (destination ``D+I``, origin ``O+I``, intra ``I``);
        axis 2 is (total, intra, origin, destination) as in LeSage's
        ``calc_effects``.
        """
        d, o, w = np.broadcast_arrays(
            *(
                np.atleast_1d(np.asarray(r, dtype=np.float64))
                for r in (rho_d, rho_o, rho_w)
            )
        )
        ends = (self.lo, self.hi)
        least = np.min(
            [1 - o * a - (d + w * a) * b for a in ends for b in ends], axis=0
        )
        if least.min() <= 0.0:
            i = int(np.argmin(least))
            raise ValueError(
                f"The filter is not stable at ({d[i]:.4f}, {o[i]:.4f}, {w[i]:.4f}), "
                "so the flow effects do not exist there."
            )
        sums = np.empty((12, d.size))
        for i in range(0, d.size, self._BLOCK):
            s = slice(i, i + self._BLOCK)
            Z = self._solve(d[s], o[s], w[s])
            sums[:, s] = np.tensordot(self._mats, Z, ((1, 2), (0, 1))).real
        r = sums.reshape(3, 4, -1)  # (shock, [total, intra, row j, column j], draw)
        total, intra, row, col = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
        return np.stack([total, intra, row - intra, col - intra], axis=1).transpose(
            2, 0, 1
        )

    def _solve(self, d, o, w) -> np.ndarray:
        """``Z − ρ_o TZ − ρ_d ZTᵀ − ρ_w TZTᵀ = bbᵀ`` for every draw, ``(K, K, G)``.

        ``T`` is upper triangular, so the last column and row come first.
        """
        T, b = self._T, self._b
        K = b.size
        Z = np.zeros((K, K, d.size), dtype=complex)
        for k in reversed(range(K)):
            later = np.tensordot(Z[:, k + 1 :], T[k, k + 1 :], (1, 0))
            rhs = b[:, None] * b[k] + d * later + w * (T @ later)
            left, right = 1.0 - d * T[k, k], o + w * T[k, k]
            for i in reversed(range(K)):
                known = rhs[i] + right * (T[i, i + 1 :] @ Z[i + 1 :, k])
                Z[i, k] = known / (left - right * T[i, i])
        return Z


def _small_filter(z, w, h, F, lo: float, hi: float):
    r"""``H``, ``b``, ``C`` with ``F(μ) = Cᵀ(I − μH)⁻¹b``, from the fit to ``h·F``.

    With support points ``z_j`` and weights ``w_j``, AAA gives
    ``F(μ) = c Σ_j w_j h_j F_j / (μ − z_j)``, where ``1/c`` is

    .. math::

        h(\mu) \sum_j \frac{w_j}{\mu - z_j}
        = \sum_j \frac{w_j h_j}{\mu - z_j} + \alpha\mu + \beta .

    So ``F(μ) = Σ_j ℓ_j F_j``, and the ``ℓ_j = c w_j h_j/(μ − z_j)`` and ``c`` solve
    linear equations in which ``μ`` enters linearly: ``(μ − z_j) ℓ_j = w_j h_j c``
    and ``Σ_j ℓ_j + (αμ + β) c = 1``.
    """
    m = z.size
    alpha, beta = lo * hi * w.sum(), w @ (lo * hi * z - lo - hi)
    A = np.zeros((m + 1, m + 1), dtype=w.dtype)
    A[:m, :m] = -np.diag(z)
    A[:m, m] = -w * h
    A[m] = np.append(np.ones(m), beta)
    H = -np.linalg.solve(A, np.diag(np.append(np.ones(m), alpha)))
    b = np.linalg.solve(A, np.eye(m + 1)[m])
    # In units where each F_j has length one, rounding is relative to F.
    size = np.append(np.linalg.norm(F, axis=1), 1.0 / np.abs(w * h).max())
    C = np.vstack([F, np.zeros(F.shape[1])]) / size[:, None]
    return size[:, None] * H / size, size * b, C


def aspatial_sums(n: int) -> np.ndarray:
    """:class:`FlowEffectSums` for the mean ``Xβ``, ``(1, 3, 4)``: a shock stays on its flow
    (Thomas-Agnan and LeSage 2014, Table 83.1)."""
    other = (n - 1) / n
    return np.array(
        [[[1.0, 1 / n, 0.0, other], [1.0, 1 / n, other, 0.0], [1 / n, 1 / n, 0.0, 0.0]]]
    )


def flow_effects(
    sums: np.ndarray,
    beta_d: np.ndarray,
    beta_o: np.ndarray,
    beta_intra: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """LeSage / Thomas-Agnan scalar effects for every draw.

    Implements the decomposition of Thomas-Agnan & LeSage (2014, §83.5).  The
    destination shock for predictor p places ``β_d`` on every flow whose
    destination is unit ``j`` and ``β_d + β_intra`` on the intraunit flow
    ``(j, j)`` (``X_intra`` is built from ``X_dest``); the origin shock places
    ``β_o`` on every flow whose origin is ``j``.  Both are linear in β, so the
    response sums are ``β_d·S_{D+I} + β_intra·S_I`` and ``β_o·S_{O+I}`` with the
    unit-shock sums from :class:`FlowEffectSums`.

    Parameters
    ----------
    sums : ndarray, shape (G, 3, 4)
        From :class:`FlowEffectSums`.
    beta_d, beta_o : ndarray, shape (G, k_d) and (G, k_o)
    beta_intra : ndarray, shape (G, k_d), optional
        Coefficients on the ``intra_*`` block; ``None`` means zero.

    Returns
    -------
    dict
        Per-side keys ``"dest_<eff>"`` (G, k_d) and ``"orig_<eff>"`` (G, k_o)
        and combined keys ``<eff>``: the sum of the two sides when
        ``k_d == k_o`` (same variables), else their concatenation.
    """
    beta_d = np.atleast_2d(beta_d)
    beta_o = np.atleast_2d(beta_o)
    k_d, k_o = beta_d.shape[1], beta_o.shape[1]
    S_DI, S_OI, S_I = sums[:, 0, :], sums[:, 1, :], sums[:, 2, :]  # (G, 4)
    dest = beta_d[:, :, None] * S_DI[:, None, :]  # (G, k_d, 4)
    if beta_intra is not None:
        dest = dest + np.atleast_2d(beta_intra)[:, :, None] * S_I[:, None, :]
    orig = beta_o[:, :, None] * S_OI[:, None, :]

    out: dict[str, np.ndarray] = {}
    for side, arr in (("dest", dest), ("orig", orig)):
        total, intra, origin, destination = (arr[..., i] for i in range(4))
        out[f"{side}_total"] = total
        out[f"{side}_intraunit"] = intra
        out[f"{side}_origin"] = origin
        out[f"{side}_destination"] = destination
        out[f"{side}_network"] = total - origin - destination - intra
    for eff in EFFECT_KEYS:
        if k_d == k_o:
            out[eff] = out[f"dest_{eff}"] + out[f"orig_{eff}"]
        else:
            out[eff] = np.concatenate([out[f"dest_{eff}"], out[f"orig_{eff}"]], axis=1)
    return out
