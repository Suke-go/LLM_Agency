from __future__ import annotations

import pytest

from afpt.assignment import assign_responses_to_raters


def test_assign_responses_to_raters_avoids_same_prompt_per_rater():
    responses = [
        {"response_id": "r1", "prompt_id": "p1", "participant_a": "a1"},
        {"response_id": "r2", "prompt_id": "p1", "participant_a": "a1"},
        {"response_id": "r3", "prompt_id": "p2", "participant_a": "a2"},
        {"response_id": "r4", "prompt_id": "p2", "participant_a": "a2"},
    ]

    assignments = assign_responses_to_raters(
        responses,
        [f"b{i}" for i in range(1, 9)],
        ratings_per_response=2,
        responses_per_rater=2,
        seed=1,
    )

    assert len(assignments) == 8
    by_response = {}
    prompts_by_rater = {}
    for assignment in assignments:
        by_response[assignment.response_id] = by_response.get(assignment.response_id, 0) + 1
        prompts_by_rater.setdefault(assignment.rater_id, set()).add(assignment.prompt_id)
    assert set(by_response.values()) == {2}
    for rater_assignments in _group_by_rater(assignments).values():
        prompt_ids = [assignment.prompt_id for assignment in rater_assignments]
        assert len(prompt_ids) == len(set(prompt_ids))


def test_assignment_rejects_insufficient_capacity():
    responses = [{"response_id": "r1", "prompt_id": "p1"}]

    with pytest.raises(ValueError, match="capacity"):
        assign_responses_to_raters(
            responses,
            ["b1"],
            ratings_per_response=2,
            responses_per_rater=1,
        )


def _group_by_rater(assignments):
    grouped = {}
    for assignment in assignments:
        grouped.setdefault(assignment.rater_id, []).append(assignment)
    return grouped
