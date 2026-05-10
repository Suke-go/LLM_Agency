"""Local intrinsic dimensionality estimators for AF-PT diagnostics."""

from __future__ import annotations

try:  # pragma: no cover - exercised by environments without numpy.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def require_numpy():
    if np is None:  # pragma: no cover
        raise ImportError(
            "AF-PT LID estimators require numpy. Install numpy or skip LID tests."
        )
    return np


def _positive_distances(distances, *, eps: float):
    xp = require_numpy()
    d = xp.asarray(distances, dtype=float).reshape(-1)
    if d.size < 2:
        raise ValueError("at least two neighbor distances are required")
    if xp.any(~xp.isfinite(d)):
        raise ValueError("distances must be finite")
    d = xp.sort(d[d > eps])
    if d.size < 2:
        raise ValueError("at least two positive neighbor distances are required")
    return d


def lid_mle(distances, *, k: int | None = None, eps: float = 1e-12) -> float:
    """Maximum-likelihood LID estimate from nearest-neighbor distances.

    The estimator is ``-k / sum(log(r_i / r_k))`` for the first ``k`` positive
    distances. ``r_k`` is the largest selected radius.
    """

    xp = require_numpy()
    d = _positive_distances(distances, eps=eps)
    if k is None:
        k = int(d.size)
    if k < 2:
        raise ValueError("k must be at least 2")
    if k > d.size:
        raise ValueError(f"k={k} exceeds available positive distances {d.size}")

    neighbors = d[:k]
    radius = float(neighbors[-1])
    if radius <= eps:
        raise ValueError("largest neighbor distance must be positive")
    log_ratios = xp.log(neighbors / radius)
    denom = float(log_ratios.sum())
    if abs(denom) <= eps:
        return float("inf")
    return float(-k / denom)


def harmonic_mean_id(distances, *, k: int | None = None, eps: float = 1e-12) -> float:
    """Harmonic-mean intrinsic dimensionality estimate.

    This returns the harmonic mean of per-neighbor scale dimensions
    ``log(i / k) / log(r_i / r_k)`` over the first ``k - 1`` neighbors. It is a
    stable companion diagnostic to the LID MLE for small CPU-only experiments.
    """

    xp = require_numpy()
    d = _positive_distances(distances, eps=eps)
    if k is None:
        k = int(d.size)
    if k < 2:
        raise ValueError("k must be at least 2")
    if k > d.size:
        raise ValueError(f"k={k} exceeds available positive distances {d.size}")

    neighbors = d[:k]
    radius = float(neighbors[-1])
    ratios = neighbors[:-1] / radius
    ranks = xp.arange(1, k, dtype=float) / float(k)

    valid = (ratios > eps) & (ratios < 1.0)
    if not xp.any(valid):
        return float("inf")

    dims = xp.log(ranks[valid]) / xp.log(ratios[valid])
    dims = dims[xp.isfinite(dims) & (dims > eps)]
    if dims.size == 0:
        return float("inf")
    return float(dims.size / xp.sum(1.0 / dims))


def neighbor_distances(points, query=None, *, metric: str = "euclidean"):
    """Compute sorted distances from ``query`` to rows in ``points``.

    If ``query`` is omitted, the first point is used and excluded from the
    returned distances. Supported metrics are ``euclidean`` and ``cosine``.
    """

    xp = require_numpy()
    arr = xp.asarray(points, dtype=float)
    if arr.ndim != 2:
        raise ValueError("points must be a 2D array")

    if query is None:
        if arr.shape[0] < 2:
            raise ValueError("at least two points are required when query is omitted")
        q = arr[0]
        candidates = arr[1:]
    else:
        q = xp.asarray(query, dtype=float).reshape(-1)
        candidates = arr

    if candidates.shape[1] != q.shape[0]:
        raise ValueError("query and points must have the same feature dimension")

    if metric == "euclidean":
        distances = xp.linalg.norm(candidates - q, axis=1)
    elif metric == "cosine":
        q_norm = xp.linalg.norm(q)
        c_norm = xp.linalg.norm(candidates, axis=1)
        denom = xp.maximum(q_norm * c_norm, 1e-12)
        distances = 1.0 - (candidates @ q) / denom
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")
    return xp.sort(distances)
