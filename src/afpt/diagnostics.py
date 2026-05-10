"""CPU-only diagnostics for AF-PT Study 1.

The functions in this module are intentionally small and dependency-light.
They use NumPy when available and otherwise fail with an actionable error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

try:  # pragma: no cover - exercised by environments without numpy.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def require_numpy():
    """Return numpy or raise a clear dependency error."""

    if np is None:  # pragma: no cover
        raise ImportError(
            "AF-PT CPU diagnostics require numpy. Install numpy or skip tests "
            "that exercise src.afpt diagnostics."
        )
    return np


def as_array(x, *, dtype=float):
    """Convert input to a NumPy array with a clear error if NumPy is missing."""

    xp = require_numpy()
    return xp.asarray(x, dtype=dtype)


def normalize(x, *, axis: int | None = None, eps: float = 1e-12):
    """Return L2-normalized vectors.

    Zero-length vectors are left at zero instead of producing NaNs.
    """

    xp = require_numpy()
    arr = xp.asarray(x, dtype=float)
    norm = xp.linalg.norm(arr, axis=axis, keepdims=True)
    safe = xp.where(norm > eps, norm, 1.0)
    return arr / safe


def cosine(a, b, *, eps: float = 1e-12) -> float:
    """Cosine similarity between two vectors."""

    xp = require_numpy()
    av = xp.asarray(a, dtype=float).reshape(-1)
    bv = xp.asarray(b, dtype=float).reshape(-1)
    if av.shape != bv.shape:
        raise ValueError(f"cosine requires equal shapes, got {av.shape} and {bv.shape}")
    denom = xp.linalg.norm(av) * xp.linalg.norm(bv)
    if denom <= eps:
        return 0.0
    return float(xp.dot(av, bv) / denom)


@dataclass(frozen=True)
class PurityDiagnostic:
    """Diagnostic values for one agency vector against an agency plane."""

    is_pure: bool
    max_axis_cosine: float
    residual_norm: float
    reason: str


def purity_fallback(
    agency_vector,
    plane_basis,
    *,
    cosine_threshold: float = 0.95,
    residual_threshold: float = 1e-6,
) -> PurityDiagnostic:
    """Fallback purity decision for agency-plane construction.

    A vector is considered unsuitable for adding as a new independent axis when
    it is already close to an existing plane axis or has very small residual
    after projection onto the current plane.
    """

    xp = require_numpy()
    a = xp.asarray(agency_vector, dtype=float).reshape(-1)
    basis = xp.asarray(plane_basis, dtype=float)

    if basis.size == 0:
        return PurityDiagnostic(False, 0.0, float(xp.linalg.norm(a)), "empty_plane")
    if basis.ndim == 1:
        basis = basis.reshape(1, -1)
    if basis.shape[1] != a.shape[0]:
        raise ValueError(
            f"basis dimension {basis.shape[1]} does not match vector dimension {a.shape[0]}"
        )

    unit_basis = normalize(basis, axis=1)
    unit_a = normalize(a)
    axis_cosines = unit_basis @ unit_a
    max_axis_cosine = float(axis_cosines.max(initial=0.0))

    projection = unit_basis.T @ (unit_basis @ a)
    residual_norm = float(xp.linalg.norm(a - projection))

    if max_axis_cosine >= cosine_threshold:
        return PurityDiagnostic(
            True,
            max_axis_cosine,
            residual_norm,
            "axis_cosine_threshold",
        )
    if residual_norm <= residual_threshold:
        return PurityDiagnostic(
            True,
            max_axis_cosine,
            residual_norm,
            "small_plane_residual",
        )
    return PurityDiagnostic(False, max_axis_cosine, residual_norm, "independent")


def compare_random_baseline(
    score_fn: Callable,
    observed,
    *,
    n_trials: int = 256,
    random_state: int | None = None,
    generator: Callable | None = None,
) -> dict:
    """Compare an observed score to random baseline samples.

    This is a reusable skeleton for AF-PT random-baseline experiments. By
    default, random samples are drawn from a standard normal distribution with
    the same shape as ``observed`` and passed to ``score_fn``. A custom
    ``generator(rng, observed)`` can be supplied for study-specific null models.
    """

    xp = require_numpy()
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")

    observed_arr = xp.asarray(observed, dtype=float)
    rng = xp.random.default_rng(random_state)
    observed_score = float(score_fn(observed_arr))
    baseline_scores = []

    for _ in range(n_trials):
        sample = (
            generator(rng, observed_arr)
            if generator is not None
            else rng.normal(size=observed_arr.shape)
        )
        baseline_scores.append(float(score_fn(sample)))

    baseline = xp.asarray(baseline_scores, dtype=float)
    p_value = float((xp.count_nonzero(baseline >= observed_score) + 1) / (n_trials + 1))
    return {
        "observed": observed_score,
        "baseline_mean": float(baseline.mean()),
        "baseline_std": float(baseline.std(ddof=1)) if n_trials > 1 else 0.0,
        "p_value_greater_equal": p_value,
        "n_trials": n_trials,
        "baseline_scores": baseline,
    }


def pairwise_cosines(vectors: Iterable) -> object:
    """Return the cosine-similarity matrix for a collection of vectors."""

    xp = require_numpy()
    arr = xp.asarray(list(vectors), dtype=float)
    if arr.ndim != 2:
        raise ValueError("pairwise_cosines expects a 2D array-like input")
    unit = normalize(arr, axis=1)
    return unit @ unit.T
