from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="AF-PT intervention tests require numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afpt.interventions import (
    InterventionSpec,
    afpt_plane_tilt,
    apply_layer_mask,
    caa_add,
    merge_token_update,
    should_apply_at_step,
    tilt_1d,
)


def test_afpt_plane_tilt_rotates_inside_plane_and_preserves_full_norm():
    hidden = np.array([3.0, 4.0, 12.0])
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    tilted = afpt_plane_tilt(hidden, basis, math.pi / 2.0)

    assert tilted == pytest.approx([-4.0, 3.0, 12.0])
    assert np.linalg.norm(tilted) == pytest.approx(np.linalg.norm(hidden))


def test_afpt_plane_tilt_supports_batched_hidden_states():
    hidden = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    tilted = afpt_plane_tilt(hidden, basis, math.pi)

    assert np.allclose(tilted, [[-1.0, 0.0, 2.0], [0.0, -1.0, 3.0]])
    assert np.linalg.norm(tilted, axis=1) == pytest.approx(np.linalg.norm(hidden, axis=1))


def test_afpt_plane_tilt_rejects_non_orthonormal_basis():
    hidden = np.array([1.0, 2.0])
    basis = np.array([[1.0, 0.0], [1.0, 0.0]])

    with pytest.raises(ValueError, match="orthonormal"):
        afpt_plane_tilt(hidden, basis, 0.5)


def test_1d_tilt_preserves_norm_and_increases_direction_component():
    hidden = np.array([1.0, 1.0])
    direction = np.array([1.0, 0.0])

    tilted = tilt_1d(hidden, direction, math.pi / 8.0)

    assert np.linalg.norm(tilted) == pytest.approx(np.linalg.norm(hidden))
    assert tilted[0] > hidden[0]


def test_1d_tilt_rejects_collinear_vector_when_residual_direction_is_needed():
    with pytest.raises(ValueError, match="collinear"):
        tilt_1d(np.array([2.0, 0.0]), np.array([1.0, 0.0]), math.pi / 8.0)


def test_caa_add_applies_scaled_direction_without_normalizing_when_requested():
    hidden = np.array([[1.0, 1.0], [2.0, 2.0]])
    direction = np.array([2.0, -1.0])

    steered = caa_add(hidden, direction, coefficient=0.5, normalize_direction=False)

    assert np.allclose(steered, [[2.0, 0.5], [3.0, 1.5]])


def test_token_update_replaces_only_selected_sequence_position():
    original = np.zeros((2, 3, 4))
    edited = np.ones((2, 3, 4))

    merged = merge_token_update(original, edited, token_index=1)

    assert np.allclose(merged[:, 0, :], 0.0)
    assert np.allclose(merged[:, 1, :], 1.0)
    assert np.allclose(merged[:, 2, :], 0.0)


def test_layer_mask_merges_broadcastable_positions_only():
    original = np.zeros((1, 3, 2))
    edited = np.ones((1, 3, 2))
    mask = np.array([[True, False, True]])

    merged = apply_layer_mask(original, edited, mask)

    assert np.allclose(merged, [[[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]])


def test_step_mask_uses_half_open_interval_and_stride():
    spec = InterventionSpec(
        layer=2,
        kind="caa_add",
        vector_key="refusal",
        step_start=2,
        step_end=7,
        step_stride=2,
    )

    assert not should_apply_at_step(spec, 1)
    assert should_apply_at_step(spec, 2)
    assert not should_apply_at_step(spec, 3)
    assert should_apply_at_step(spec, 4)
    assert not should_apply_at_step(spec, 7)


def test_shape_validation_rejects_non_finite_hidden_values():
    with pytest.raises(ValueError, match="finite"):
        caa_add(np.array([1.0, np.nan]), np.array([1.0, 0.0]))


def test_gpu_scripts_do_not_import_transformers_at_module_import_time():
    sys.modules.pop("gpu_generate_import_check", None)
    before = "transformers" in sys.modules
    path = ROOT / "scripts" / "gpu_generate.py"
    spec = importlib.util.spec_from_file_location("gpu_generate_import_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert ("transformers" in sys.modules) is before


def test_layer_mask_rejects_non_broadcastable_shape():
    original = np.zeros((2, 3, 4))
    edited = np.ones((2, 3, 4))
    bad_mask = np.ones((3, 2), dtype=bool)

    with pytest.raises(ValueError, match="layer_mask shape"):
        apply_layer_mask(original, edited, bad_mask)


def test_token_index_uses_second_to_last_sequence_axis_with_negative_index():
    original = np.zeros((1, 3, 2))
    edited = np.ones((1, 3, 2))

    merged = merge_token_update(original, edited, token_index=-1)

    assert np.allclose(merged[:, 0, :], 0.0)
    assert np.allclose(merged[:, 1, :], 0.0)
    assert np.allclose(merged[:, 2, :], 1.0)


def test_gpu_hook_design_documents_generate_cache_and_study_split():
    text = (ROOT / "docs" / "gpu_hook_design.md").read_text(encoding="utf-8")

    assert "model.generate" in text
    assert "use_cache=False" in text
    assert "output_hidden_states=True" in text
    assert "Study 1" in text
    assert "Study 2/3" in text
