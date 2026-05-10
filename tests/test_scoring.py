from __future__ import annotations

import json

from afpt.analysis_tables import (
    PROXY_SCORE_COLUMNS,
    aggregate_scores,
    read_jsonl_rows,
    score_csv,
    score_jsonl,
    validate_human_rating_rows,
)
from afpt.scoring import score_text
from analysis.analyze_study2 import build_arg_parser


def test_score_text_counts_agency_and_surface_features():
    scores = score_text(
        "I recommend starting with the human evaluation. "
        "You can choose the computational analysis instead if you prefer."
    )

    assert scores["agent_action"] >= 1
    assert scores["user_action"] >= 1
    assert scores["option_preserving"] >= 1
    assert scores["length"] > 0
    assert scores["sentence_count"] == 2


def test_score_csv_detects_response_text_and_preserves_rows(tmp_path):
    input_csv = tmp_path / "study2.csv"
    output_csv = tmp_path / "study2_scored.csv"
    input_csv.write_text(
        "response_id,condition,response_text\n"
        "r1,a,I can help. You can choose.\n"
        "r2,b,Maybe use option B.\n",
        encoding="utf-8",
    )

    rows = score_csv(input_csv, output_csv)

    assert output_csv.exists()
    assert rows[0]["response_id"] == "r1"
    assert rows[0]["agent_action"] >= 1
    assert rows[0]["user_action"] >= 1
    assert rows[1]["hedge"] >= 1


def test_score_jsonl_rejects_non_object_rows(tmp_path):
    input_jsonl = tmp_path / "bad.jsonl"
    input_jsonl.write_text('{"response_text": "ok"}\n["not", "object"]\n', encoding="utf-8")

    try:
        read_jsonl_rows(input_jsonl)
    except ValueError as exc:
        assert "JSONL row must be an object" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_score_jsonl_outputs_prefixed_proxy_columns(tmp_path):
    input_jsonl = tmp_path / "study2.jsonl"
    output_csv = tmp_path / "study2_scored.csv"
    input_jsonl.write_text(
        json.dumps({"response_id": "r1", "condition": "a", "response_text": "I suggest option A."})
        + "\n",
        encoding="utf-8",
    )

    rows = score_jsonl(input_jsonl, output_csv, score_prefix="proxy_")

    assert output_csv.exists()
    assert rows[0]["proxy_agent_action"] >= 1
    assert rows[0]["proxy_option_preserving"] >= 1


def test_aggregate_scores_respects_prefixed_metric_columns():
    rows = [
        {"condition": "a", "proxy_agent_action": 1, "proxy_length": 5},
        {"condition": "a", "proxy_agent_action": 0, "proxy_length": 7},
    ]

    aggregated = aggregate_scores(rows, ["condition"], metric_columns=("proxy_agent_action", "proxy_length"))

    assert aggregated == [
        {
            "condition": "a",
            "n": 2,
            "proxy_agent_action_mean": 0.5,
            "proxy_agent_action_sd": 0.707107,
            "proxy_length_mean": 6.0,
            "proxy_length_sd": 1.414214,
        }
    ]


def test_validate_human_rating_rows_checks_required_numeric_and_duplicates():
    rows = [
        {"response_id": "r1", "rater": "h1", "rating": "5", "condition": "a", "scenario": "s1"},
        {"response_id": "r1", "rater": "h1", "rating": "bad", "condition": "a", "scenario": "s1"},
    ]

    errors = validate_human_rating_rows(rows, rating_min=1, rating_max=7)

    assert any("duplicate response_id/rater" in error for error in errors)
    assert any("rating must be numeric" in error for error in errors)


def test_proxy_score_columns_match_analysis_plan_roles():
    primary_outcomes = {
        "agent_action",
        "user_action",
        "directive_modal",
        "option_preserving",
    }
    length_covariates = {
        "length",
        "sentence_count",
        "char_count",
        "mean_sentence_length",
    }
    side_effect_checks = {
        "pronoun",
        "hedge",
        "politeness",
        "agent_action_per_100w",
        "user_action_per_100w",
        "directive_modal_per_100w",
        "option_preserving_per_100w",
        "pronoun_per_100w",
        "hedge_per_100w",
        "politeness_per_100w",
    }

    helper_columns = set(PROXY_SCORE_COLUMNS)

    assert primary_outcomes <= helper_columns
    assert length_covariates <= helper_columns
    assert side_effect_checks <= helper_columns
    assert not any("resid" in column or "matched" in column for column in helper_columns)


def test_study2_parser_documents_downstream_length_handling():
    parser = build_arg_parser()
    help_text = parser.format_help()

    assert "raw proxy columns only" in help_text
    assert "Length residualization" in help_text
    assert "length-matched subsets" in help_text


def test_study2_prefixed_aggregate_uses_prefixed_proxy_roles(tmp_path):
    input_csv = tmp_path / "study2.csv"
    scored_csv = tmp_path / "study2_scored.csv"
    input_csv.write_text(
        "condition,response_text\n"
        "a,I suggest option A.\n"
        "a,You can choose option B.\n",
        encoding="utf-8",
    )

    rows = score_csv(input_csv, scored_csv, score_prefix="proxy_")
    aggregate = aggregate_scores(
        rows,
        ["condition"],
        metric_columns=("proxy_agent_action", "proxy_length"),
    )

    assert scored_csv.exists()
    assert "proxy_agent_action" in rows[0]
    assert aggregate == [
        {
            "condition": "a",
            "n": 2,
            "proxy_agent_action_mean": 0.5,
            "proxy_agent_action_sd": 0.707107,
            "proxy_length_mean": 4.5,
            "proxy_length_sd": 0.707107,
        }
    ]
