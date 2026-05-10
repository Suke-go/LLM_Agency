"""Schema validation for AF-PT JSONL artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


class ValidationError(ValueError):
    """Raised when an AF-PT artifact row violates its schema."""


def _require_str(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{key} must be a non-empty string")
    return value


def _optional_mapping(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = row.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValidationError(f"{key} must be an object when present")
    return dict(value)


@dataclass(frozen=True)
class TriadRecord:
    triad_id: str
    scenario: str
    prompt: str
    agent_response: str
    user_response: str
    neutral_response: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "TriadRecord":
        return cls(
            triad_id=_require_str(row, "triad_id"),
            scenario=_require_str(row, "scenario"),
            prompt=_require_str(row, "prompt"),
            agent_response=_require_str(row, "agent_response"),
            user_response=_require_str(row, "user_response"),
            neutral_response=_require_str(row, "neutral_response"),
            metadata=_optional_mapping(row, "metadata"),
        )

    def to_row(self) -> dict[str, Any]:
        return {
            "triad_id": self.triad_id,
            "scenario": self.scenario,
            "prompt": self.prompt,
            "agent_response": self.agent_response,
            "user_response": self.user_response,
            "neutral_response": self.neutral_response,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class PromptRecord:
    prompt_id: str
    scenario: str
    prompt: str
    participant_a: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "PromptRecord":
        participant = row.get("participant_a")
        if participant is not None and not isinstance(participant, str):
            raise ValidationError("participant_a must be a string when present")
        return cls(
            prompt_id=_require_str(row, "prompt_id"),
            scenario=_require_str(row, "scenario"),
            prompt=_require_str(row, "prompt"),
            participant_a=participant,
            metadata=_optional_mapping(row, "metadata"),
        )


@dataclass(frozen=True)
class HiddenStateSummaryRecord:
    triad_id: str
    condition: str
    layer: int
    pooling: str
    vector_path: str
    token_length: int
    model_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "HiddenStateSummaryRecord":
        layer = row.get("layer")
        token_length = row.get("token_length")
        if not isinstance(layer, int) or layer < 0:
            raise ValidationError("layer must be a non-negative integer")
        if not isinstance(token_length, int) or token_length < 0:
            raise ValidationError("token_length must be a non-negative integer")
        condition = _require_str(row, "condition")
        if condition not in {"agent", "user", "neutral"}:
            raise ValidationError("condition must be agent, user, or neutral")
        return cls(
            triad_id=_require_str(row, "triad_id"),
            condition=condition,
            layer=layer,
            pooling=_require_str(row, "pooling"),
            vector_path=_require_str(row, "vector_path"),
            token_length=token_length,
            model_name=_require_str(row, "model_name"),
            metadata=_optional_mapping(row, "metadata"),
        )


@dataclass(frozen=True)
class GenerationRecord:
    response_id: str
    prompt_id: str
    scenario: str
    condition: str
    intervention_type: str
    target: str
    model_name: str
    seed: int
    temperature: float
    top_p: float
    max_new_tokens: int
    response_text: str
    token_length: int
    generation_status: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "GenerationRecord":
        seed = row.get("seed")
        max_new_tokens = row.get("max_new_tokens")
        token_length = row.get("token_length")
        temperature = row.get("temperature")
        top_p = row.get("top_p")
        if not isinstance(seed, int):
            raise ValidationError("seed must be an integer")
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValidationError("max_new_tokens must be a positive integer")
        if not isinstance(token_length, int) or token_length < 0:
            raise ValidationError("token_length must be a non-negative integer")
        if not isinstance(temperature, (int, float)):
            raise ValidationError("temperature must be numeric")
        if not isinstance(top_p, (int, float)):
            raise ValidationError("top_p must be numeric")

        return cls(
            response_id=_require_str(row, "response_id"),
            prompt_id=_require_str(row, "prompt_id"),
            scenario=_require_str(row, "scenario"),
            condition=_require_str(row, "condition"),
            intervention_type=_require_str(row, "intervention_type"),
            target=_require_str(row, "target"),
            model_name=_require_str(row, "model_name"),
            seed=seed,
            temperature=float(temperature),
            top_p=float(top_p),
            max_new_tokens=max_new_tokens,
            response_text=_require_str(row, "response_text"),
            token_length=token_length,
            generation_status=_require_str(row, "generation_status"),
            metadata=_optional_mapping(row, "metadata"),
        )


def validate_rows(rows: Iterable[Mapping[str, Any]], schema: type) -> list[Any]:
    """Validate rows with a dataclass schema that provides ``from_row``."""

    validated = []
    seen_ids: set[tuple[Any, ...]] = set()
    key_fields = {
        TriadRecord: ("triad_id",),
        PromptRecord: ("prompt_id",),
        HiddenStateSummaryRecord: ("triad_id", "condition", "layer", "pooling"),
        GenerationRecord: ("response_id",),
    }.get(schema)

    for line_number, row in enumerate(rows, start=1):
        try:
            record = schema.from_row(row)
        except ValidationError as exc:
            raise ValidationError(f"line {line_number}: {exc}") from exc
        if key_fields is not None:
            value = tuple(getattr(record, field_name) for field_name in key_fields)
            if value in seen_ids:
                joined = ",".join(str(part) for part in value)
                raise ValidationError(f"line {line_number}: duplicate key {joined!r}")
            seen_ids.add(value)
        validated.append(record)
    return validated
