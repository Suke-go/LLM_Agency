"""Lightweight preparation checks before writing AF-PT JSONL artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .data_contracts import PromptRecord, TriadRecord, ValidationError


TEXT_UNITS = {"chars", "words"}


@dataclass(frozen=True)
class PrepIssue:
    """One data-preparation finding."""

    code: str
    row_index: int | None
    field: str | None
    message: str


@dataclass(frozen=True)
class IdCheckResult:
    """Result of checking an ID column before schema validation."""

    id_field: str
    total_rows: int
    empty: tuple[PrepIssue, ...] = field(default_factory=tuple)
    duplicates: tuple[PrepIssue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.empty and not self.duplicates


@dataclass(frozen=True)
class PromptAcceptanceCriteria:
    """Study 2/3 prompt adoption thresholds."""

    min_words: int = 3
    max_words: int = 240
    allowed_scenarios: frozenset[str] | None = None
    require_participant_a: bool = False


@dataclass(frozen=True)
class PromptAcceptanceResult:
    """Per-prompt adoption decision for Study 2/3 prompt pools."""

    prompt_id: str | None
    row_index: int
    accepted: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


def text_length(value: Any, *, unit: str = "words") -> int:
    """Return a simple character or whitespace-token length."""

    if unit not in TEXT_UNITS:
        raise ValueError(f"unit must be one of {sorted(TEXT_UNITS)}")
    text = "" if value is None else str(value).strip()
    if unit == "chars":
        return len(text)
    return len(text.split())


def length_ratio(numerator: Any, denominator: Any, *, unit: str = "words") -> float:
    """Compute a guarded text-length ratio.

    A non-empty numerator over an empty denominator returns ``float("inf")``;
    two empty values return ``1.0`` so equal missing lengths do not trigger a
    divide-by-zero error during exploratory QA.
    """

    top = text_length(numerator, unit=unit)
    bottom = text_length(denominator, unit=unit)
    if bottom == 0:
        return 1.0 if top == 0 else float("inf")
    return top / bottom


def triad_length_ratios(
    rows: Iterable[Mapping[str, Any]],
    *,
    unit: str = "words",
) -> list[dict[str, float | str | None]]:
    """Compute response-length ratios for Study 1 triad candidates."""

    output: list[dict[str, float | str | None]] = []
    for row in rows:
        output.append(
            {
                "triad_id": _optional_text(row.get("triad_id")),
                "agent_over_neutral": length_ratio(
                    row.get("agent_response"), row.get("neutral_response"), unit=unit
                ),
                "user_over_neutral": length_ratio(
                    row.get("user_response"), row.get("neutral_response"), unit=unit
                ),
                "agent_over_user": length_ratio(
                    row.get("agent_response"), row.get("user_response"), unit=unit
                ),
            }
        )
    return output


def check_empty_or_duplicate_ids(
    rows: Iterable[Mapping[str, Any]],
    id_field: str,
) -> IdCheckResult:
    """Find blank and duplicate IDs while preserving row positions."""

    materialized = list(rows)
    first_seen: dict[str, int] = {}
    empty: list[PrepIssue] = []
    duplicates: list[PrepIssue] = []

    for index, row in enumerate(materialized):
        value = row.get(id_field) if isinstance(row, Mapping) else None
        normalized = value.strip() if isinstance(value, str) else ""
        if not normalized:
            empty.append(
                PrepIssue(
                    code="empty_id",
                    row_index=index,
                    field=id_field,
                    message=f"{id_field} is empty",
                )
            )
            continue
        if normalized in first_seen:
            duplicates.append(
                PrepIssue(
                    code="duplicate_id",
                    row_index=index,
                    field=id_field,
                    message=f"{id_field} {normalized!r} duplicates row {first_seen[normalized]}",
                )
            )
        else:
            first_seen[normalized] = index

    return IdCheckResult(
        id_field=id_field,
        total_rows=len(materialized),
        empty=tuple(empty),
        duplicates=tuple(duplicates),
    )


def scenario_counts(rows: Iterable[Mapping[str, Any]], *, scenario_field: str = "scenario") -> dict[str, int]:
    """Count non-empty scenarios for balance checks."""

    counts: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        scenario = _optional_text(row.get(scenario_field))
        if scenario:
            counts[scenario] += 1
    return dict(sorted(counts.items()))


def evaluate_prompt_acceptance(
    rows: Iterable[Mapping[str, Any]],
    *,
    criteria: PromptAcceptanceCriteria | None = None,
) -> list[PromptAcceptanceResult]:
    """Check Study 2/3 prompt candidates against lightweight adoption rules."""

    criteria = criteria or PromptAcceptanceCriteria()
    materialized = list(rows)
    id_result = check_empty_or_duplicate_ids(materialized, "prompt_id")
    duplicate_indexes = {issue.row_index for issue in id_result.duplicates}
    empty_indexes = {issue.row_index for issue in id_result.empty}

    results: list[PromptAcceptanceResult] = []
    for index, row in enumerate(materialized):
        reasons: list[str] = []
        prompt_id = _optional_text(row.get("prompt_id")) if isinstance(row, Mapping) else None

        if index in empty_indexes:
            reasons.append("empty_prompt_id")
        if index in duplicate_indexes:
            reasons.append("duplicate_prompt_id")
        try:
            prompt = PromptRecord.from_row(row)
        except (AttributeError, ValidationError) as exc:
            reasons.append(f"schema_error:{exc}")
            results.append(
                PromptAcceptanceResult(
                    prompt_id=prompt_id,
                    row_index=index,
                    accepted=False,
                    reasons=tuple(reasons),
                )
            )
            continue

        word_count = text_length(prompt.prompt, unit="words")
        if word_count < criteria.min_words:
            reasons.append("prompt_too_short")
        if word_count > criteria.max_words:
            reasons.append("prompt_too_long")
        if criteria.allowed_scenarios is not None and prompt.scenario not in criteria.allowed_scenarios:
            reasons.append("scenario_not_allowed")
        if criteria.require_participant_a and not prompt.participant_a:
            reasons.append("missing_participant_a")

        results.append(
            PromptAcceptanceResult(
                prompt_id=prompt.prompt_id,
                row_index=index,
                accepted=not reasons,
                reasons=tuple(reasons),
            )
        )
    return results


def accepted_prompts(
    rows: Sequence[Mapping[str, Any]],
    *,
    criteria: PromptAcceptanceCriteria | None = None,
) -> list[Mapping[str, Any]]:
    """Return rows accepted by ``evaluate_prompt_acceptance``."""

    decisions = evaluate_prompt_acceptance(rows, criteria=criteria)
    return [row for row, decision in zip(rows, decisions) if decision.accepted]


def validate_triad_prep_rows(rows: Iterable[Mapping[str, Any]]) -> tuple[PrepIssue, ...]:
    """Run lightweight preflight checks before emitting triad JSONL."""

    issues: list[PrepIssue] = []
    materialized = list(rows)
    id_result = check_empty_or_duplicate_ids(materialized, "triad_id")
    issues.extend(id_result.empty)
    issues.extend(id_result.duplicates)

    for index, row in enumerate(materialized):
        try:
            TriadRecord.from_row(row)
        except ValidationError as exc:
            issues.append(
                PrepIssue(
                    code="schema_error",
                    row_index=index,
                    field=None,
                    message=str(exc),
                )
            )
    return tuple(issues)


def _optional_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None
