"""Activation intervention primitives for AF-PT GPU runs.

This module intentionally keeps the core math small and CPU-testable. Model
and framework-specific wiring belongs in the hook helpers near the bottom, and
Transformers is never imported here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Literal, Sequence

try:  # pragma: no cover - exercised by environments without numpy.
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


InterventionKind = Literal["afpt_2d_tilt", "tilt_1d", "caa_add"]


def require_numpy():
    """Return numpy or raise a clear dependency error."""

    if np is None:  # pragma: no cover
        raise ImportError(
            "AF-PT intervention math requires numpy. Install numpy or skip "
            "tests that exercise src.afpt.interventions."
        )
    return np


@dataclass(frozen=True)
class InterventionSpec:
    """Configuration for one activation intervention at one model layer."""

    layer: int
    kind: InterventionKind
    angle_radians: float | None = None
    coefficient: float | None = None
    token_index: int | None = None
    step_start: int | None = None
    step_end: int | None = None
    step_stride: int | None = None
    basis_key: str | None = None
    vector_key: str | None = None
    layer_mask_key: str | None = None
    normalize_direction: bool = True


def afpt_plane_tilt(hidden, basis, angle_radians: float, *, atol: float = 1e-6):
    """Rotate hidden states inside a 2D orthonormal AF-PT plane.

    ``hidden`` may be a single vector with shape ``(d,)`` or any batch shape
    ending in ``d``. ``basis`` must have shape ``(2, d)`` and be orthonormal.
    The component outside the plane is copied unchanged, so the full vector
    norm is preserved up to floating-point tolerance.
    """

    xp = require_numpy()
    _validate_finite_scalar(angle_radians, "angle_radians")
    arr = _as_hidden_array(hidden)
    b = _as_plane_basis(basis, arr.shape[-1], atol=atol)

    cos_theta = xp.cos(angle_radians)
    sin_theta = xp.sin(angle_radians)
    coords = arr @ b.T
    rotated_coords = xp.stack(
        (
            coords[..., 0] * cos_theta - coords[..., 1] * sin_theta,
            coords[..., 0] * sin_theta + coords[..., 1] * cos_theta,
        ),
        axis=-1,
    )
    projection = coords @ b
    rotated_projection = rotated_coords @ b
    return arr - projection + rotated_projection


def tilt_1d(hidden, direction, angle_radians: float, *, eps: float = 1e-12):
    """Tilt hidden states toward a 1D direction while preserving L2 norm.

    The vector is decomposed into ``alpha * unit_direction + residual``. The
    angle of that two-part decomposition is shifted by ``angle_radians`` while
    retaining the residual direction. If a vector is exactly collinear with the
    direction, a non-zero tilt is undefined because there is no residual
    direction to rotate into.
    """

    xp = require_numpy()
    _validate_finite_scalar(angle_radians, "angle_radians")
    arr = _as_hidden_array(hidden)
    unit = _unit_direction(direction, arr.shape[-1], eps=eps)

    total_norm = xp.linalg.norm(arr, axis=-1, keepdims=True)
    alpha = arr @ unit
    residual = arr - alpha[..., None] * unit
    residual_norm = xp.linalg.norm(residual, axis=-1)

    current_angle = xp.arctan2(alpha, residual_norm)
    next_angle = current_angle + angle_radians
    next_alpha = total_norm[..., 0] * xp.sin(next_angle)
    next_residual_norm = total_norm[..., 0] * xp.cos(next_angle)

    needs_residual = xp.abs(next_residual_norm) > eps
    lacks_residual = residual_norm <= eps
    if bool(xp.any(needs_residual & lacks_residual)):
        raise ValueError("cannot 1D-tilt a collinear vector without an orthogonal residual")

    safe_residual_norm = xp.where(residual_norm > eps, residual_norm, 1.0)
    residual_unit = residual / safe_residual_norm[..., None]
    return next_alpha[..., None] * unit + next_residual_norm[..., None] * residual_unit


def caa_add(hidden, direction, coefficient: float = 1.0, *, normalize_direction: bool = True):
    """Apply a CAA-style additive steering vector to hidden states."""

    xp = require_numpy()
    _validate_finite_scalar(coefficient, "coefficient")
    arr = _as_hidden_array(hidden)
    vector = xp.asarray(direction, dtype=float).reshape(-1)
    if vector.shape[0] != arr.shape[-1]:
        raise ValueError(f"direction dimension {vector.shape[0]} does not match hidden dimension {arr.shape[-1]}")
    if normalize_direction:
        norm = float(xp.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("direction must be non-zero when normalize_direction=True")
        vector = vector / norm
    return arr + coefficient * vector


def merge_token_update(original, edited, token_index: int | None = None):
    """Merge edited hidden states into selected token positions.

    Token selection uses the second-to-last axis as the sequence axis, matching
    common transformer hidden-state shape ``(batch, sequence, hidden_dim)``.
    ``token_index=None`` applies the edited tensor everywhere.
    """

    xp = require_numpy()
    before = _as_hidden_array(original)
    after = _as_hidden_array(edited)
    _require_same_shape(before, after, "original", "edited")
    if token_index is None:
        return after
    if before.ndim < 2:
        raise ValueError("token_index requires hidden states with a sequence axis")
    seq_len = before.shape[-2]
    if not -seq_len <= token_index < seq_len:
        raise ValueError(f"token_index {token_index} is outside sequence length {seq_len}")
    merged = xp.array(before, copy=True)
    indexer = [slice(None)] * before.ndim
    indexer[-2] = token_index
    merged[tuple(indexer)] = after[tuple(indexer)]
    return merged


def apply_layer_mask(original, edited, layer_mask):
    """Merge edited states where a layer/position mask is true.

    The mask may match the hidden tensor shape exactly or omit the final hidden
    dimension, e.g. ``(batch, sequence)`` for ``(batch, sequence, hidden_dim)``.
    This pure helper captures the intended AF-PT layer-mask policy before the
    GPU hook is converted to torch-native math.
    """

    xp = require_numpy()
    before = _as_hidden_array(original)
    after = _as_hidden_array(edited)
    _require_same_shape(before, after, "original", "edited")
    mask = xp.asarray(layer_mask, dtype=bool)
    if mask.shape == before.shape[:-1]:
        mask = mask[..., None]
    try:
        return xp.where(mask, after, before)
    except ValueError as exc:
        raise ValueError(
            f"layer_mask shape {mask.shape} is not broadcastable to hidden shape {before.shape}"
        ) from exc


def should_apply_at_step(spec: InterventionSpec, step: int | None) -> bool:
    """Return whether an intervention should run at a generation step.

    ``step_start`` and ``step_end`` form a half-open interval
    ``[step_start, step_end)``. ``step_stride`` keeps every Nth step from the
    start of that interval. ``step=None`` means the caller is in a prefill or
    unknown phase; interventions with no step mask still apply.
    """

    if step is None:
        return spec.step_start is None and spec.step_end is None and spec.step_stride is None
    if step < 0:
        raise ValueError("step must be non-negative")
    _validate_step_mask(spec)
    start = 0 if spec.step_start is None else spec.step_start
    if step < start:
        return False
    if spec.step_end is not None and step >= spec.step_end:
        return False
    if spec.step_stride is not None and (step - start) % spec.step_stride != 0:
        return False
    return True


def apply_intervention(hidden, spec: InterventionSpec, *, basis=None, vector=None):
    """Apply one intervention spec to a NumPy-compatible hidden tensor."""

    if spec.kind == "afpt_2d_tilt":
        if basis is None:
            raise ValueError("afpt_2d_tilt requires basis")
        if spec.angle_radians is None:
            raise ValueError("afpt_2d_tilt requires angle_radians")
        return afpt_plane_tilt(hidden, basis, spec.angle_radians)
    if spec.kind == "tilt_1d":
        if vector is None:
            raise ValueError("tilt_1d requires vector")
        if spec.angle_radians is None:
            raise ValueError("tilt_1d requires angle_radians")
        return tilt_1d(hidden, vector, spec.angle_radians)
    if spec.kind == "caa_add":
        if vector is None:
            raise ValueError("caa_add requires vector")
        return caa_add(
            hidden,
            vector,
            coefficient=1.0 if spec.coefficient is None else spec.coefficient,
            normalize_direction=spec.normalize_direction,
        )
    raise ValueError(f"unsupported intervention kind {spec.kind!r}")


def register_forward_hooks(
    model,
    specs: Sequence[InterventionSpec],
    *,
    activation_bank: dict[str, object],
    layer_resolver: Callable[[object, int], object] | None = None,
    step_provider: Callable[[], int | None] | None = None,
) -> list[object]:
    """Register forward hooks for AF-PT interventions.

    This is GPU-runner scaffolding. It avoids importing torch at module import
    time, but hook execution is expected to receive torch tensors from the
    selected model.

    Hook design notes:
    - layer routing is explicit via ``spec.layer`` and ``layer_resolver``;
    - step masking is evaluated with ``should_apply_at_step`` using a mutable
      generation-step provider when the runner wires one in;
    - token masking edits only the sequence axis selected by
      ``spec.token_index``;
    - layer masks come from ``activation_bank[spec.layer_mask_key]`` and are
      expected to broadcast across the hidden dimension.

    The NumPy intervention functions above define the intended math; the TODO
    in ``_make_hook`` marks the framework-specific torch implementation that
    should be finalized on the GPU machine.
    """

    handles = []
    resolver = layer_resolver or resolve_transformer_layer
    for spec in specs:
        validate_intervention_spec(spec)
        layer_module = resolver(model, spec.layer)
        handles.append(
            layer_module.register_forward_hook(
                _make_hook(spec, activation_bank, step_provider=step_provider)
            )
        )
    return handles


def validate_intervention_spec(spec: InterventionSpec) -> None:
    """Validate fields that are independent of model state."""

    if spec.layer < 0:
        raise ValueError("layer must be non-negative")
    _validate_step_mask(spec)
    if spec.kind in {"afpt_2d_tilt", "tilt_1d"} and spec.angle_radians is None:
        raise ValueError(f"{spec.kind} requires angle_radians")
    if spec.angle_radians is not None:
        _validate_finite_scalar(spec.angle_radians, "angle_radians")
    if spec.coefficient is not None:
        _validate_finite_scalar(spec.coefficient, "coefficient")
    if spec.kind == "afpt_2d_tilt" and not spec.basis_key:
        raise ValueError("afpt_2d_tilt requires basis_key for hook execution")
    if spec.kind in {"tilt_1d", "caa_add"} and not spec.vector_key:
        raise ValueError(f"{spec.kind} requires vector_key for hook execution")


def resolve_transformer_layer(model, layer: int):
    """Resolve a decoder block by common Hugging Face model attributes."""

    candidates: Iterable[object] = (
        getattr(model, "model", None),
        getattr(model, "transformer", None),
        model,
    )
    for candidate in candidates:
        if candidate is None:
            continue
        layers = getattr(candidate, "layers", None) or getattr(candidate, "h", None)
        if layers is not None:
            return layers[layer]
    raise AttributeError("could not resolve transformer layers; pass layer_resolver explicitly")


def _make_hook(
    spec: InterventionSpec,
    activation_bank: dict[str, object],
    *,
    step_provider: Callable[[], int | None] | None = None,
):
    def hook(_module, _inputs, output):
        _require_torch()
        current_step = (
            step_provider()
            if step_provider is not None
            else activation_bank.get("_current_step")
        )
        if not should_apply_at_step(spec, current_step):
            return output

        hidden = output[0] if isinstance(output, tuple) else output

        edited = _torch_apply_intervention(hidden, spec, activation_bank)
        if spec.token_index is not None:
            edited = _torch_merge_token_update(hidden, edited, spec.token_index)
        if spec.layer_mask_key:
            mask = activation_bank[spec.layer_mask_key]
            edited = _torch_apply_layer_mask(hidden, edited, mask)

        if isinstance(output, tuple):
            return (edited, *output[1:])
        return edited

    return hook


def _torch_apply_intervention(hidden, spec: InterventionSpec, activation_bank: dict[str, object]):
    torch = _require_torch()
    if spec.kind == "afpt_2d_tilt":
        basis = _torch_like(activation_bank[spec.basis_key], hidden)
        return _torch_afpt_plane_tilt(hidden, basis, float(spec.angle_radians))
    if spec.kind == "tilt_1d":
        vector = _torch_like(activation_bank[spec.vector_key], hidden)
        return _torch_tilt_1d(hidden, vector, float(spec.angle_radians))
    if spec.kind == "caa_add":
        vector = _torch_like(activation_bank[spec.vector_key], hidden)
        if spec.normalize_direction:
            norm = torch.linalg.norm(vector)
            if float(norm.detach().cpu()) == 0.0:
                raise ValueError("direction must be non-zero when normalize_direction=True")
            vector = vector / norm
        coefficient = 1.0 if spec.coefficient is None else float(spec.coefficient)
        return hidden + coefficient * vector
    raise ValueError(f"unsupported intervention kind {spec.kind!r}")


def _torch_afpt_plane_tilt(hidden, basis, angle_radians: float):
    torch = _require_torch()
    if basis.shape != (2, hidden.shape[-1]):
        raise ValueError(f"basis must have shape (2, {hidden.shape[-1]}), got {tuple(basis.shape)}")
    coords = hidden @ basis.T
    c = math.cos(angle_radians)
    s = math.sin(angle_radians)
    rotated = torch.stack(
        (
            coords[..., 0] * c - coords[..., 1] * s,
            coords[..., 0] * s + coords[..., 1] * c,
        ),
        dim=-1,
    )
    projection = coords @ basis
    rotated_projection = rotated @ basis
    return hidden - projection + rotated_projection


def _torch_tilt_1d(hidden, direction, angle_radians: float, *, eps: float = 1e-12):
    torch = _require_torch()
    vector = direction.reshape(-1)
    if vector.shape[0] != hidden.shape[-1]:
        raise ValueError(f"direction dimension {vector.shape[0]} does not match hidden dimension {hidden.shape[-1]}")
    norm = torch.linalg.norm(vector)
    if float(norm.detach().cpu()) <= eps:
        raise ValueError("direction must be non-zero")
    unit = vector / norm
    total_norm = torch.linalg.norm(hidden, dim=-1, keepdim=True)
    alpha = (hidden * unit).sum(dim=-1)
    residual = hidden - alpha.unsqueeze(-1) * unit
    residual_norm = torch.linalg.norm(residual, dim=-1)
    current_angle = torch.atan2(alpha, residual_norm)
    next_angle = current_angle + angle_radians
    next_alpha = total_norm[..., 0] * torch.sin(next_angle)
    next_residual_norm = total_norm[..., 0] * torch.cos(next_angle)

    needs_residual = torch.abs(next_residual_norm) > eps
    lacks_residual = residual_norm <= eps
    if bool(torch.any(needs_residual & lacks_residual).detach().cpu()):
        raise ValueError("cannot 1D-tilt a collinear vector without an orthogonal residual")
    safe_residual_norm = torch.where(residual_norm > eps, residual_norm, torch.ones_like(residual_norm))
    residual_unit = residual / safe_residual_norm.unsqueeze(-1)
    return next_alpha.unsqueeze(-1) * unit + next_residual_norm.unsqueeze(-1) * residual_unit


def _torch_merge_token_update(original, edited, token_index: int):
    _require_torch()
    if original.shape != edited.shape:
        raise ValueError(f"original shape {tuple(original.shape)} does not match edited shape {tuple(edited.shape)}")
    if original.ndim < 2:
        raise ValueError("token_index requires hidden states with a sequence axis")
    seq_len = original.shape[-2]
    if not -seq_len <= token_index < seq_len:
        raise ValueError(f"token_index {token_index} is outside sequence length {seq_len}")
    merged = original.clone()
    indexer = [slice(None)] * original.ndim
    indexer[-2] = token_index
    merged[tuple(indexer)] = edited[tuple(indexer)]
    return merged


def _torch_apply_layer_mask(original, edited, layer_mask):
    torch = _require_torch()
    if original.shape != edited.shape:
        raise ValueError(f"original shape {tuple(original.shape)} does not match edited shape {tuple(edited.shape)}")
    mask = _torch_like(layer_mask, original, dtype=torch.bool)
    if mask.shape == original.shape[:-1]:
        mask = mask.unsqueeze(-1)
    try:
        return torch.where(mask, edited, original)
    except RuntimeError as exc:
        raise ValueError(
            f"layer_mask shape {tuple(mask.shape)} is not broadcastable to hidden shape {tuple(original.shape)}"
        ) from exc


def _torch_like(value, hidden, *, dtype=None):
    torch = _require_torch()
    if torch.is_tensor(value):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(device=hidden.device, dtype=hidden.dtype if dtype is None else dtype)


def _as_hidden_array(hidden):
    xp = require_numpy()
    arr = xp.asarray(hidden, dtype=float)
    if arr.ndim < 1:
        raise ValueError("hidden must be at least 1D")
    if arr.shape[-1] <= 0:
        raise ValueError("hidden dimension must be non-empty")
    if not xp.all(xp.isfinite(arr)):
        raise ValueError("hidden must contain only finite values")
    return arr


def _as_plane_basis(basis, hidden_dim: int, *, atol: float):
    xp = require_numpy()
    b = xp.asarray(basis, dtype=float)
    if b.shape != (2, hidden_dim):
        raise ValueError(f"basis must have shape (2, {hidden_dim}), got {b.shape}")
    if not xp.all(xp.isfinite(b)):
        raise ValueError("basis must contain only finite values")
    gram = b @ b.T
    if not xp.allclose(gram, xp.eye(2), atol=atol):
        raise ValueError("basis must be orthonormal for norm-preserving plane tilt")
    return b


def _unit_direction(direction, hidden_dim: int, *, eps: float):
    xp = require_numpy()
    vector = xp.asarray(direction, dtype=float).reshape(-1)
    if vector.shape[0] != hidden_dim:
        raise ValueError(f"direction dimension {vector.shape[0]} does not match hidden dimension {hidden_dim}")
    if not xp.all(xp.isfinite(vector)):
        raise ValueError("direction must contain only finite values")
    norm = float(xp.linalg.norm(vector))
    if norm <= eps:
        raise ValueError("direction must be non-zero")
    return vector / norm


def _validate_finite_scalar(value: float, name: str) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _require_same_shape(left, right, left_name: str, right_name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{left_name} shape {left.shape} does not match {right_name} shape {right.shape}")


def _validate_step_mask(spec: InterventionSpec) -> None:
    for name in ("step_start", "step_end"):
        value = getattr(spec, name)
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative")
    if spec.step_stride is not None and spec.step_stride <= 0:
        raise ValueError("step_stride must be positive")
    if spec.step_start is not None and spec.step_end is not None and spec.step_start > spec.step_end:
        raise ValueError("step_start must be less than or equal to step_end")


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on GPU environment.
        raise ImportError("forward hooks require torch on the GPU host") from exc
    return torch
