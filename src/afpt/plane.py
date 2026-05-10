"""Agency-plane construction utilities for AF-PT Study 1."""

from __future__ import annotations

from dataclasses import dataclass

try:  # pragma: no cover - exercised by environments without numpy.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def require_numpy():
    if np is None:  # pragma: no cover
        raise ImportError(
            "AF-PT agency-plane construction requires numpy. Install numpy or "
            "skip plane-construction tests."
        )
    return np


def _as_2d(vectors):
    xp = require_numpy()
    arr = xp.asarray(vectors, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("vectors must be a 1D or 2D array-like input")
    return arr


@dataclass(frozen=True)
class PlaneBuildResult:
    """Result of agency-plane construction."""

    basis: object
    accepted_indices: tuple[int, ...]
    rejected_indices: tuple[int, ...]
    residual_norms: tuple[float, ...]


def gram_schmidt(vectors, *, eps: float = 1e-10) -> PlaneBuildResult:
    """Build an orthonormal basis with classical Gram-Schmidt."""

    xp = require_numpy()
    arr = _as_2d(vectors)
    basis = []
    accepted = []
    rejected = []
    residuals = []

    for idx, vector in enumerate(arr):
        residual = vector.astype(float, copy=True)
        for axis in basis:
            residual = residual - xp.dot(residual, axis) * axis
        norm = float(xp.linalg.norm(residual))
        residuals.append(norm)
        if norm > eps:
            basis.append(residual / norm)
            accepted.append(idx)
        else:
            rejected.append(idx)

    if basis:
        basis_arr = xp.vstack(basis)
    else:
        basis_arr = xp.empty((0, arr.shape[1]), dtype=float)
    return PlaneBuildResult(
        basis=basis_arr,
        accepted_indices=tuple(accepted),
        rejected_indices=tuple(rejected),
        residual_norms=tuple(residuals),
    )


def build_agency_plane(
    agency_vectors,
    *,
    eps: float = 1e-10,
    max_axes: int | None = None,
) -> PlaneBuildResult:
    """Construct an orthonormal agency plane from agency direction vectors."""

    if max_axes is not None and max_axes < 0:
        raise ValueError("max_axes must be non-negative or None")

    result = gram_schmidt(agency_vectors, eps=eps)
    if max_axes is None or result.basis.shape[0] <= max_axes:
        return result

    xp = require_numpy()
    keep = tuple(range(max_axes))
    accepted = result.accepted_indices[:max_axes]
    rejected = result.accepted_indices[max_axes:] + result.rejected_indices
    return PlaneBuildResult(
        basis=xp.asarray(result.basis)[list(keep)],
        accepted_indices=accepted,
        rejected_indices=rejected,
        residual_norms=result.residual_norms,
    )


def project_onto_plane(vector, basis):
    """Project ``vector`` onto an orthonormal plane basis."""

    xp = require_numpy()
    v = xp.asarray(vector, dtype=float).reshape(-1)
    b = _as_2d(basis)
    if b.shape[0] == 0:
        return xp.zeros_like(v)
    if b.shape[1] != v.shape[0]:
        raise ValueError(f"basis dimension {b.shape[1]} does not match vector dimension {v.shape[0]}")
    return b.T @ (b @ v)


def plane_residual(vector, basis) -> float:
    """Return the norm of the vector component outside the plane."""

    xp = require_numpy()
    v = xp.asarray(vector, dtype=float).reshape(-1)
    return float(xp.linalg.norm(v - project_onto_plane(v, basis)))


def plane_coordinates(vector, basis):
    """Return coordinates of ``vector`` in an orthonormal plane basis."""

    xp = require_numpy()
    v = xp.asarray(vector, dtype=float).reshape(-1)
    b = _as_2d(basis)
    if b.shape[1] != v.shape[0]:
        raise ValueError(f"basis dimension {b.shape[1]} does not match vector dimension {v.shape[0]}")
    return b @ v


def is_in_plane(vector, basis, *, residual_threshold: float = 1e-6) -> bool:
    """Whether a vector is explained by the agency plane within tolerance."""

    return plane_residual(vector, basis) <= residual_threshold
