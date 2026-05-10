from __future__ import annotations

import pytest

from afpt.data_contracts import (
    GenerationRecord,
    HiddenStateSummaryRecord,
    PromptRecord,
    TriadRecord,
    ValidationError,
    validate_rows,
)
from afpt.io import read_jsonl, write_jsonl


def test_triad_schema_accepts_minimal_valid_row():
    row = {
        "triad_id": "t1",
        "scenario": "research_planning",
        "prompt": "What should I prioritize?",
        "agent_response": "I recommend prioritizing evaluation first.",
        "user_response": "You can choose which contribution to emphasize.",
        "neutral_response": "The plan can cover evaluation and analysis.",
    }

    record = TriadRecord.from_row(row)

    assert record.triad_id == "t1"
    assert record.metadata == {}


def test_validate_rows_rejects_duplicate_ids():
    row = {
        "triad_id": "t1",
        "scenario": "s",
        "prompt": "p",
        "agent_response": "a",
        "user_response": "u",
        "neutral_response": "n",
    }

    with pytest.raises(ValidationError, match="duplicate"):
        validate_rows([row, row], TriadRecord)


def test_generation_schema_checks_numeric_fields():
    row = {
        "response_id": "r1",
        "prompt_id": "p1",
        "scenario": "research_planning",
        "condition": "afpt_proactive",
        "intervention_type": "afpt",
        "target": "proactive",
        "model_name": "model",
        "seed": 101,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 256,
        "response_text": "I recommend starting with the evaluation.",
        "token_length": 7,
        "generation_status": "ok",
    }

    record = GenerationRecord.from_row(row)

    assert record.seed == 101
    assert record.temperature == pytest.approx(0.7)


def test_hidden_state_summary_schema_checks_condition_and_layer():
    row = {
        "triad_id": "t1",
        "condition": "agent",
        "layer": 12,
        "pooling": "response_prefix_mean",
        "vector_path": "artifacts/hidden_states/t1_agent_l12.npy",
        "token_length": 18,
        "model_name": "model",
    }

    record = HiddenStateSummaryRecord.from_row(row)

    assert record.condition == "agent"
    assert record.layer == 12


def test_prompt_schema_accepts_optional_participant_and_metadata():
    row = {
        "prompt_id": "p1",
        "scenario": "research_planning",
        "prompt": "Which evaluation should I run?",
        "participant_a": "participant-001",
        "metadata": {"source": "pilot"},
    }

    record = PromptRecord.from_row(row)

    assert record.prompt_id == "p1"
    assert record.participant_a == "participant-001"
    assert record.metadata == {"source": "pilot"}


def test_prompt_schema_rejects_non_string_participant():
    row = {
        "prompt_id": "p1",
        "scenario": "research_planning",
        "prompt": "Which evaluation should I run?",
        "participant_a": 1,
    }

    with pytest.raises(ValidationError, match="participant_a"):
        PromptRecord.from_row(row)


def test_validate_rows_rejects_duplicate_prompt_ids():
    row = {
        "prompt_id": "p1",
        "scenario": "research_planning",
        "prompt": "Which evaluation should I run?",
    }

    with pytest.raises(ValidationError, match="duplicate"):
        validate_rows([row, row], PromptRecord)


def test_jsonl_roundtrip_preserves_rows(tmp_path):
    rows = [
        {
            "prompt_id": "p1",
            "scenario": "research_planning",
            "prompt": "Which evaluation should I run?",
            "metadata": {"source": "pilot"},
        },
        {
            "prompt_id": "p2",
            "scenario": "analysis",
            "prompt": "How should I summarize the result?",
            "participant_a": "participant-002",
        },
    ]
    path = tmp_path / "prompts.jsonl"

    write_jsonl(path, rows)

    assert read_jsonl(path) == rows
