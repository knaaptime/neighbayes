"""Kronecker-product spatial weight utilities for flow (O-D) models.

Provides helpers to build destination, origin, and origin–destination weight matrices
from a single n×n :class:`libpysal.graph.Graph` using Kronecker products,
following :cite:t:`lesage2008SpatialEconometric`.

The N×N flow weight matrices are:

.. math::

    W_d = I_n \\otimes W \\quad (\\text{destination effects})

    W_o = W \\otimes I_n \\quad (\\text{origin effects})

    W_w = W \\otimes W \\quad (\\text{network / origin-destination effects})

where :math:`N = n^2` is the total number of O-D pairs and :math:`n` is the
number of spatial units.

Examples
--------
>>> import libpysal
>>> G = libpysal.graph.Graph.build_contiguity(gdf).transform("r")
>>> W_d, W_o, W_w = flow_weight_matrices(G).values()
>>> dm = flow_design_matrix(X, dist=dist_matrix)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from libpysal.graph import Graph


def _graph_to_csr(G: Graph) -> sp.csr_matrix:
    """Extract the CSR sparse matrix from a :class:`libpysal.graph.Graph`.

    Raises ``TypeError`` if *G* is not a Graph.
    """
    if not isinstance(G, Graph):
        raise TypeError(
            f"G must be a libpysal.graph.Graph, got {type(G).__name__}. "
            "Convert a legacy libpysal.weights.W with Graph.from_W(w)."
        )
    return G.sparse.tocsr().astype(np.float64)


def _weights_to_csr(W) -> sp.csr_matrix:
    """Coerce spatial weights to a CSR matrix, accepting a Graph or a matrix.

    Flow models take their ``n×n`` regional weights as ``W`` (mirroring the
    other spatial models); this helper accepts a :class:`libpysal.graph.Graph`
    (row-standardized) or a scipy-sparse / dense array and never densifies a
    sparse input.
    """
    if isinstance(W, Graph):
        return _graph_to_csr(W)
    if sp.issparse(W):
        return W.tocsr().astype(np.float64)
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise TypeError(
            "W must be a libpysal.graph.Graph or a square (n×n) weights matrix; "
            f"got array with shape {getattr(arr, 'shape', None)}."
        )
    return sp.csr_matrix(arr)


def destination_weights(G: Graph) -> sp.csr_matrix:
    """Build the N×N destination weight matrix :math:`W_d = I_n \\otimes W`.

    A non-zero entry at position :math:`(i \\cdot n + j,\\; i \\cdot n + k)`
    indicates that destination *k* is a spatial neighbor of destination *j*
    (for flows originating from *i*).

    Parameters
    ----------
    G :
        Row-standardized :class:`libpysal.graph.Graph` of shape *n×n*.

    Returns
    -------
    scipy.sparse.csr_matrix
        :math:`N \\times N` destination weight matrix (:math:`N = n^2`).
    """
    W = _weights_to_csr(G)
    n = W.shape[0]
    return sp.kron(sp.eye(n, format="csr"), W, format="csr")


def origin_weights(G: Graph) -> sp.csr_matrix:
    """Build the N×N origin weight matrix :math:`W_o = W \\otimes I_n`.

    A non-zero entry at position :math:`(i \\cdot n + j,\\; k \\cdot n + j)`
    indicates that origin *k* is a spatial neighbor of origin *i*
    (for flows terminating at *j*).

    Parameters
    ----------
    G :
        Row-standardized :class:`libpysal.graph.Graph` of shape *n×n*.

    Returns
    -------
    scipy.sparse.csr_matrix
        :math:`N \\times N` origin weight matrix (:math:`N = n^2`).
    """
    W = _weights_to_csr(G)
    n = W.shape[0]
    return sp.kron(W, sp.eye(n, format="csr"), format="csr")


def od_weights(G: Graph) -> sp.csr_matrix:
    """Build the N×N origin–destination weight matrix :math:`W_w = W \\otimes W`.

    Captures joint origin-destination neighborhood structure: a non-zero
    entry at :math:`(i \\cdot n + j,\\; k \\cdot n + l)` indicates that
    origin *k* neighbors *i* AND destination *l* neighbors *j*.

    Parameters
    ----------
    G :
        Row-standardized :class:`libpysal.graph.Graph` of shape *n×n*.

    Returns
    -------
    scipy.sparse.csr_matrix
        :math:`N \\times N` origin–destination weight matrix (:math:`N = n^2`).
    """
    W = _weights_to_csr(G)
    return sp.kron(W, W, format="csr")


def flow_weight_matrices(G: Graph) -> dict[str, sp.csr_matrix]:
    """Build all three N×N flow weight matrices from a single Graph.

    Parameters
    ----------
    G :
        Row-standardized :class:`libpysal.graph.Graph` of shape *n×n*.

    Returns
    -------
    dict[str, scipy.sparse.csr_matrix]
        Dictionary with keys ``"destination"``, ``"origin"``, ``"od"``.
    """
    W = _weights_to_csr(G)
    n = W.shape[0]
    eye = sp.eye(n, format="csr")
    return {
        "destination": sp.kron(eye, W, format="csr"),
        "origin": sp.kron(W, eye, format="csr"),
        "od": sp.kron(W, W, format="csr"),
    }


def flow_lags(G, V, T: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(W_d V, W_o V, W_w V)`` without forming the ``N × N`` Kronecker matrices.

    With ``N = n²`` pairs, ``W_d = I⊗W``, ``W_o = W⊗I`` and ``W_w = W⊗W``.  On
    the flow array ``Y`` (origins × destinations, the row-major order of the
    flow vec) these are ``YWᵀ``, ``WY`` and ``WYWᵀ``: a few ``n × n`` sparse
    products instead of matrices with up to ``nnz(W)²`` entries.

    Parameters
    ----------
    G : Graph or sparse matrix
        The ``n × n`` spatial weights.
    V : ndarray, shape ``(T·N,)`` or ``(T·N, k)``
        Flow vector(s); for panels, periods stacked time-first.
    T : int, default 1
        Number of stacked periods (each lagged separately).

    Returns
    -------
    tuple of ndarray
        Destination, origin and network lags, each shaped like ``V``.
    """
    W = _weights_to_csr(G)
    n = W.shape[0]
    V = np.asarray(V, dtype=np.float64)
    shape = V.shape
    k = int(np.prod(shape[1:])) if V.ndim > 1 else 1
    # (T, o, d, k) → origins first, all other axes flattened into columns.
    Y = V.reshape(T, n, n, k).transpose(1, 0, 2, 3).reshape(n, -1)  # [o, (t,d,c)]
    WY = (W @ Y).reshape(n, T, n, k)  # W acting on origins

    def _right(Z):  # Z[o, t, d, c] → Σ_d' W[d, d'] Z[o, t, d', c]
        Zd = Z.transpose(2, 0, 1, 3).reshape(n, -1)
        return (W @ Zd).reshape(n, n, T, k).transpose(1, 2, 0, 3)

    Y4 = Y.reshape(n, T, n, k)
    lag_d = _right(Y4)
    lag_o = WY
    lag_w = _right(WY)

    def _back(Z):
        return Z.transpose(1, 0, 2, 3).reshape(shape)

    return _back(lag_d), _back(lag_o), _back(lag_w)


@dataclass
class FlowDesignMatrix:
    """Combined design matrix for an O-D flow regression.

    Attributes
    ----------
    X_dest : np.ndarray, shape (N, k_d)
        Destination-side characteristics: :math:`\\iota_n \\otimes X_d`.
    X_orig : np.ndarray, shape (N, k_o)
        Origin-side characteristics: :math:`X_o \\otimes \\iota_n`.
    X_intra : np.ndarray, shape (N, k_d)
        Intra-zonal characteristics (non-zero only on the diagonal of the
        flow matrix): rows of *X_d* selected by ``vec(I_n)``.
        Uses destination-side columns because
        :func:`flow_design_matrix` constructs
        ``X_intra = intra_indicator * X_dest``.
    intra_indicator : np.ndarray, shape (N,)
        Binary indicator for diagonal (intra-zonal) O-D pairs.
    dist_vec : np.ndarray or None, shape (N,)
        Vectorized distance/cost matrix ``vec(dist)`` if provided.
    combined : np.ndarray, shape (N, p)
        Full design matrix ready for regression.  Column order:
        intercept | intra_indicator | X_dest (k_d cols) | X_orig (k_o cols) |
        X_intra (k_d cols) [| dist (1 col if provided)].
    feature_names : list[str]
        Column labels for *combined* aligned with ``beta`` in the flow model.
    n : int
        Number of spatial units (*n*).  Flow count is :math:`N = n^2`.
    k_d : int
        Number of destination-side attribute columns.
    k_o : int
        Number of origin-side attribute columns.
    """

    X_dest: np.ndarray
    X_orig: np.ndarray
    X_intra: np.ndarray
    intra_indicator: np.ndarray
    dist_vec: np.ndarray | None
    combined: np.ndarray
    feature_names: list
    n: int
    k_d: int
    k_o: int


def flow_design_matrix(
    X: np.ndarray,
    Xo: np.ndarray | None = None,
    *,
    col_names: list[str] | None = None,
    col_names_o: list[str] | None = None,
    dist: np.ndarray | None = None,
    log_distance: bool = True,
) -> FlowDesignMatrix:
    """Build an O-D design matrix from regional attributes.

    Destination, origin and intra-zonal blocks, plus an optional distance
    column, following :cite:t:`lesage2008SpatialEconometric` (Section 4.2).

    Parameters
    ----------
    X : np.ndarray, shape (n, k_d)
        Attributes of the *n* units as destinations and, without *Xo*, as origins.
        No intercept column.
    Xo : np.ndarray, shape (n, k_o), optional
        Their attributes as origins, when these differ from *X*.
    col_names : list[str], optional
        Names for the columns of *X*.  Defaults to ``["x0", "x1", ...]``.
    col_names_o : list[str], optional
        Names for the columns of *Xo*.  Defaults to those of *X* when the two
        have equally many columns, else ``["y0", "y1", ...]``.
    dist : np.ndarray, shape (n, n), optional
        Distance or cost matrix, appended as the last column.
    log_distance : bool, default True
        Append ``log(1 + dist)``, named ``"log_distance"``, rather than ``dist``,
        named ``"dist"``.  The log matches the gravity-model convention and keeps
        the diagonal at zero.

    Returns
    -------
    FlowDesignMatrix
        The blocks and the combined design matrix.

    Notes
    -----
    The coefficients of the combined matrix are

    .. math::

        \\beta = [\\alpha,\\; \\alpha_i,\\; \\beta_d^1 \\ldots \\beta_d^{k_d},\\;
                 \\beta_o^1 \\ldots \\beta_o^{k_o},\\; \\beta_i^1 \\ldots \\beta_i^{k_d}
                 [,\\; \\gamma]]

    in the order of ``f2_sarfm.m`` in the LeSage spatial flows toolbox.  The
    intra-zonal block repeats the destination attributes on the diagonal flows.

    The intercept column is always added, because flow models are typically
    estimated on log flows, whose mean is informative.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[100.0, 50.0],     # region 0: pop=100, inc=50
    ...               [200.0, 75.0],     # region 1: pop=200, inc=75
    ...               [150.0, 60.0]])    # region 2: pop=150, inc=60
    >>> design = flow_design_matrix(X, col_names=["pop", "inc"])
    >>> design.combined.shape  # 3*3 = 9 OD pairs, 1+1+2+2+2 = 8 cols
    (9, 8)
    >>> design.feature_names[:4]
    ['intercept', 'intra_indicator', 'dest_pop', 'dest_inc']

    Different attributes for origins, and a distance column:

    >>> dist = np.array([[0.0, 10.0, 5.0],
    ...                  [10.0, 0.0, 8.0],
    ...                  [5.0, 8.0, 0.0]])
    >>> design = flow_design_matrix(X, X[:, :1], dist=dist)
    >>> design.combined.shape  # 1+1+2+1+2+1 = 8 cols
    (9, 8)
    >>> design.feature_names[-1]
    'log_distance'
    """

    def matrix(A):
        A = np.asarray(A, dtype=np.float64)
        return A[:, None] if A.ndim == 1 else A

    Xd = matrix(X)
    Xo = Xd if Xo is None else matrix(Xo)
    n, k_d = Xd.shape
    k_o = Xo.shape[1]
    if Xo.shape[0] != n:
        raise ValueError(
            f"X and Xo must have the same number of rows; got {n} and {Xo.shape[0]}."
        )
    constant = [np.flatnonzero(np.ptp(A, axis=0) == 0).tolist() for A in (Xd, Xo)]
    if any(constant):
        warnings.warn(
            f"flow_design_matrix received zero-variance columns (destination "
            f"{constant[0]}, origin {constant[1]}); they are collinear with the "
            "intercept.",
            stacklevel=2,
        )

    if col_names is None:
        col_names = [f"x{i}" for i in range(k_d)]
    if col_names_o is None:
        col_names_o = col_names if k_o == k_d else [f"y{i}" for i in range(k_o)]

    ones = np.ones((n, 1))
    intra_indicator = np.eye(n).ravel()  # vec(I_n): the diagonal flows
    X_dest = np.kron(ones, Xd)  # each row repeats its destination's attributes
    X_orig = np.kron(Xo, ones)  # each row repeats its origin's attributes
    X_intra = intra_indicator[:, None] * X_dest
    parts = [np.ones((n * n, 1)), intra_indicator[:, None], X_dest, X_orig, X_intra]
    names = ["intercept", "intra_indicator"]
    names += [f"dest_{c}" for c in col_names]
    names += [f"orig_{c}" for c in col_names_o]
    names += [f"intra_{c}" for c in col_names]

    dist_vec = None
    if dist is not None:
        dist = np.asarray(dist, dtype=np.float64)
        if dist.shape != (n, n):
            raise ValueError(
                f"dist must have shape ({n}, {n}) to match X, got {dist.shape}."
            )
        dist_vec = (np.log1p(dist) if log_distance else dist).ravel()
        parts.append(dist_vec[:, None])
        names.append("log_distance" if log_distance else "dist")

    return FlowDesignMatrix(
        X_dest=X_dest,
        X_orig=X_orig,
        X_intra=X_intra,
        intra_indicator=intra_indicator,
        dist_vec=dist_vec,
        combined=np.concatenate(parts, axis=1),
        feature_names=names,
        n=n,
        k_d=k_d,
        k_o=k_o,
    )
