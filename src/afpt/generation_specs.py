"""Serializable generation and intervention specs for GPU handoff."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal, Mapping


InterventionMode = Literal["none", "afpt_2d_tilt", "tilt_1d", "caa_add"]


@dataclass(frozen=True)
class SamplingSpec:
    """Text generation sampling controls."""

    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    do_sample: bool = False
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LayerInterventionSpec:
    """Serializable intervention descriptor for one layer."""

    layer: int
    mode: InterventionMode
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationSpec:
    """One prompt-generation job for the GPU runner."""

    generation_id: str
    model_id: str
    prompt: str
    prompt_id: str
    scenario: str
    condition: str
    intervention_type: str = "none"
    target: str = "none"
    triad_id: str | None = None
    sampling: SamplingSpec = field(default_factory=SamplingSpec)
    interventions: tuple[LayerInterventionSpec, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["interventions"] = [item.to_dict() for item in self.interventions]
        payload["sampling"] = self.sampling.to_dict()
        payload["metadata"] = dict(self.metadata)
        return payload


def generation_spec_from_mapping(record: Mapping[str, Any]) -> GenerationSpec:
    """Build a ``GenerationSpec`` from a plain mapping."""

    sampling_raw = record.get("sampling") or {}
    interventions_raw = record.get("interventions") or ()
    return GenerationSpec(
        generation_id=str(record["generation_id"]),
        model_id=str(record["model_id"]),
        prompt=str(record["prompt"]),
        prompt_id=str(record["prompt_id"]),
        scenario=str(record["scenario"]),
        condition=str(record["condition"]),
        intervention_type=str(record.get("intervention_type", "none")),
        target=str(record.get("target", "none")),
        triad_id=_optional_text(record.get("triad_id")),
        sampling=SamplingSpec(**sampling_raw),
        interventions=tuple(LayerInterventionSpec(**item) for item in interventions_raw),
        metadata=dict(record.get("metadata") or {}),
    )


def generation_specs_from_records(records: Iterable[Mapping[str, Any]]) -> tuple[GenerationSpec, ...]:
    """Build generation specs from JSON-compatible records."""

    return tuple(generation_spec_from_mapping(record) for record in records)


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
