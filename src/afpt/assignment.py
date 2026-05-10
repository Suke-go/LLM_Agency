"""Study 3 response-to-rater assignment helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import Iterable, Mapping


@dataclass(frozen=True)
class Assignment:
    rater_id: str
    response_id: str
    prompt_id: str
    participant_a: str | None
    slot: int

    def to_row(self) -> dict[str, object]:
        return {
            "rater_id": self.rater_id,
            "response_id": self.response_id,
            "prompt_id": self.prompt_id,
            "participant_a": self.participant_a,
            "slot": self.slot,
        }


def assign_responses_to_raters(
    responses: Iterable[Mapping[str, object]],
    rater_ids: Iterable[str],
    *,
    ratings_per_response: int = 3,
    responses_per_rater: int = 16,
    seed: int = 20260510,
) -> list[Assignment]:
    """Greedy Study 3 assignment with prompt-level separation.

    A rater never receives multiple conditions for the same prompt. The function
    is deterministic for a fixed seed and raises ValueError if the requested
    capacity is insufficient.
    """

    rows = [dict(row) for row in responses]
    raters = list(rater_ids)
    required = len(rows) * ratings_per_response
    capacity = len(raters) * responses_per_rater
    if capacity < required:
        raise ValueError(f"capacity {capacity} is smaller than required ratings {required}")

    rng = random.Random(seed)
    expanded = []
    for row in rows:
        for replicate in range(ratings_per_response):
            item = dict(row)
            item["_replicate"] = replicate
            expanded.append(item)
    rng.shuffle(expanded)

    assigned_by_rater: dict[str, list[Assignment]] = {rater: [] for rater in raters}
    prompts_by_rater: dict[str, set[str]] = defaultdict(set)
    counts_by_response: dict[str, int] = defaultdict(int)

    for item in expanded:
        response_id = _require(item, "response_id")
        prompt_id = _require(item, "prompt_id")
        participant_a = item.get("participant_a")
        if participant_a is not None and not isinstance(participant_a, str):
            participant_a = str(participant_a)

        candidates = [
            rater
            for rater in raters
            if len(assigned_by_rater[rater]) < responses_per_rater
            and prompt_id not in prompts_by_rater[rater]
        ]
        if not candidates:
            raise ValueError(
                "could not satisfy rater assignment constraints; increase rater count "
                "or reduce responses_per_rater"
            )
        candidates.sort(key=lambda r: (len(assigned_by_rater[r]), r))
        rater = candidates[0]
        slot = len(assigned_by_rater[rater]) + 1
        assignment = Assignment(rater, response_id, prompt_id, participant_a, slot)
        assigned_by_rater[rater].append(assignment)
        prompts_by_rater[rater].add(prompt_id)
        counts_by_response[response_id] += 1

    missing = [
        response_id
        for response_id in {_require(row, "response_id") for row in rows}
        if counts_by_response[response_id] != ratings_per_response
    ]
    if missing:
        raise ValueError(f"responses with incomplete assignment: {missing[:5]}")

    assignments = [assignment for values in assigned_by_rater.values() for assignment in values]
    return sorted(assignments, key=lambda item: (item.rater_id, item.slot))


def _require(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value
