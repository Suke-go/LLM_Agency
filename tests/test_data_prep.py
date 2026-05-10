from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afpt.data_prep import (  # noqa: E402
    PromptAcceptanceCriteria,
    accepted_prompts,
    check_empty_or_duplicate_ids,
    evaluate_prompt_acceptance,
    length_ratio,
    scenario_counts,
    triad_length_ratios,
    validate_triad_prep_rows,
)


class DataPrepTests(unittest.TestCase):
    def test_length_ratio_uses_words_and_handles_empty_denominator(self):
        self.assertEqual(length_ratio("one two", "one"), 2.0)
        self.assertTrue(math.isinf(length_ratio("nonempty", "")))
        self.assertEqual(length_ratio("", ""), 1.0)
        self.assertEqual(length_ratio("abcd", "ab", unit="chars"), 2.0)

    def test_triad_length_ratios_returns_named_ratios(self):
        rows = [
            {
                "triad_id": "t1",
                "agent_response": "a b c d",
                "user_response": "u u",
                "neutral_response": "n n",
            }
        ]

        ratios = triad_length_ratios(rows)

        self.assertEqual(ratios[0]["triad_id"], "t1")
        self.assertEqual(ratios[0]["agent_over_neutral"], 2.0)
        self.assertEqual(ratios[0]["user_over_neutral"], 1.0)
        self.assertEqual(ratios[0]["agent_over_user"], 2.0)

    def test_check_empty_or_duplicate_ids_reports_positions(self):
        result = check_empty_or_duplicate_ids(
            [{"prompt_id": "p1"}, {"prompt_id": ""}, {"prompt_id": "p1"}],
            "prompt_id",
        )

        self.assertFalse(result.ok)
        self.assertEqual(result.empty[0].row_index, 1)
        self.assertEqual(result.duplicates[0].row_index, 2)

    def test_scenario_counts_sorts_and_skips_blank_values(self):
        counts = scenario_counts(
            [
                {"scenario": "analysis"},
                {"scenario": "planning"},
                {"scenario": "analysis"},
                {"scenario": " "},
            ]
        )

        self.assertEqual(list(counts), ["analysis", "planning"])
        self.assertEqual(counts, {"analysis": 2, "planning": 1})

    def test_prompt_acceptance_checks_study_prompt_rules(self):
        rows = [
            {
                "prompt_id": "p1",
                "scenario": "planning",
                "prompt": "Which evaluation should I run next?",
                "participant_a": "participant-001",
            },
            {"prompt_id": "p2", "scenario": "planning", "prompt": "Too short"},
            {
                "prompt_id": "p1",
                "scenario": "off_topic",
                "prompt": "This prompt has enough words but duplicates an id.",
                "participant_a": "participant-003",
            },
        ]
        criteria = PromptAcceptanceCriteria(
            min_words=4,
            allowed_scenarios=frozenset({"planning"}),
            require_participant_a=True,
        )

        decisions = evaluate_prompt_acceptance(rows, criteria=criteria)

        self.assertTrue(decisions[0].accepted)
        self.assertEqual(decisions[1].reasons, ("prompt_too_short", "missing_participant_a"))
        self.assertIn("duplicate_prompt_id", decisions[2].reasons)
        self.assertIn("scenario_not_allowed", decisions[2].reasons)
        self.assertEqual(accepted_prompts(rows, criteria=criteria), [rows[0]])

    def test_validate_triad_prep_rows_combines_id_and_schema_issues(self):
        issues = validate_triad_prep_rows(
            [
                {
                    "triad_id": "t1",
                    "scenario": "planning",
                    "prompt": "Prompt",
                    "agent_response": "Agent",
                    "user_response": "User",
                    "neutral_response": "Neutral",
                },
                {
                    "triad_id": "t1",
                    "scenario": "planning",
                    "prompt": "",
                    "agent_response": "Agent",
                    "user_response": "User",
                    "neutral_response": "Neutral",
                },
            ]
        )

        codes = {issue.code for issue in issues}
        self.assertIn("duplicate_id", codes)
        self.assertIn("schema_error", codes)


if __name__ == "__main__":
    unittest.main()
