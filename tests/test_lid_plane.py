from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="AF-PT CPU diagnostics require numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afpt.diagnostics import compare_random_baseline, cosine, normalize, purity_fallback
from afpt.lid import harmonic_mean_id, lid_mle, neighbor_distances
from afpt.plane import build_agency_plane, gram_schmidt, is_in_plane, plane_residual


def test_cosine_and_normalize_handle_basic_vectors():
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([1, 1], [1, 1]) == pytest.approx(1.0)

    out = normalize([[3, 4], [0, 0]], axis=1)
    assert np.linalg.norm(out[0]) == pytest.approx(1.0)
    assert np.all(out[1] == 0.0)


def test_gram_schmidt_builds_orthonormal_agency_plane_and_rejects_dependent_axis():
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
        ]
    )

    result = gram_schmidt(vectors)

    assert result.basis.shape == (2, 3)
    assert result.accepted_indices == (0, 1)
    assert result.rejected_indices == (2,)
    assert result.basis @ result.basis.T == pytest.approx(np.eye(2))


def test_build_agency_plane_respects_max_axes():
    vectors = np.eye(4)
    result = build_agency_plane(vectors, max_axes=2)

    assert result.basis.shape == (2, 4)
    assert result.accepted_indices == (0, 1)
    assert result.rejected_indices == (2, 3)


def test_plane_residual_and_in_plane_detection():
    basis = build_agency_plane([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).basis

    assert plane_residual([2.0, -1.0, 0.0], basis) == pytest.approx(0.0)
    assert is_in_plane([2.0, -1.0, 1e-8], basis)
    assert not is_in_plane([2.0, -1.0, 0.1], basis)


def test_purity_fallback_detects_axis_cosine_and_small_residual():
    basis = build_agency_plane([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).basis

    aligned = purity_fallback([0.99, 0.01, 0.0], basis, cosine_threshold=0.98)
    assert aligned.is_pure
    assert aligned.reason == "axis_cosine_threshold"

    in_plane = purity_fallback([0.5, 0.5, 0.0], basis, cosine_threshold=0.99)
    assert in_plane.is_pure
    assert in_plane.reason == "small_plane_residual"

    independent = purity_fallback([0.0, 0.0, 1.0], basis)
    assert not independent.is_pure
    assert independent.reason == "independent"


def test_lid_mle_matches_closed_form_for_simple_distances():
    distances = np.array([1.0, 2.0, 4.0])
    expected = -3.0 / np.log(distances / distances[-1]).sum()

    assert lid_mle(distances) == pytest.approx(expected)


def test_harmonic_mean_id_is_positive_and_finite_for_non_degenerate_distances():
    estimate = harmonic_mean_id([1.0, 2.0, 4.0, 8.0])

    assert math.isfinite(estimate)
    assert estimate > 0.0


def test_neighbor_distances_supports_euclidean_and_cosine():
    points = np.array(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
        ]
    )

    assert neighbor_distances(points, metric="euclidean") == pytest.approx([1.0, math.sqrt(2)])
    assert neighbor_distances(points, metric="cosine") == pytest.approx([0.0, 1.0])


def test_random_baseline_skeleton_returns_reproducible_summary():
    def score(x):
        return float(np.linalg.norm(x))

    a = compare_random_baseline(score, np.ones(3), n_trials=8, random_state=7)
    b = compare_random_baseline(score, np.ones(3), n_trials=8, random_state=7)

    assert a["observed"] == pytest.approx(math.sqrt(3))
    assert a["baseline_scores"] == pytest.approx(b["baseline_scores"])
    assert 0.0 < a["p_value_greater_equal"] <= 1.0
