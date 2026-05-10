# Data Preparation

This module covers checks before writing Study 1 triads or Study 2/3 prompt
pools to JSONL. It is intentionally standard-library only and does not require
numpy, pandas, model weights, or GPU access.

## Utilities

`src/afpt/data_prep.py` provides:

- `length_ratio(a, b, unit="words")`: guarded text-length ratio for quick
  balance checks. `unit="chars"` is also supported.
- `triad_length_ratios(rows)`: per-triad response ratios for
  `agent_response`, `user_response`, and `neutral_response`.
- `check_empty_or_duplicate_ids(rows, id_field)`: positional blank/duplicate
  ID findings before schema validation.
- `scenario_counts(rows)`: sorted counts by non-empty `scenario`.
- `evaluate_prompt_acceptance(rows, criteria=...)`: Study 2/3 prompt adoption
  decisions with rejection reasons.
- `accepted_prompts(rows, criteria=...)`: accepted prompt rows only.
- `validate_triad_prep_rows(rows)`: triad ID and schema preflight issues.

## Study 2/3 Prompt Criteria

The default prompt adoption criteria are deliberately lightweight:

- `prompt_id`, `scenario`, and `prompt` must satisfy `PromptRecord`.
- `prompt_id` must be non-empty and unique within the candidate set.
- Prompt text must be between 3 and 240 whitespace-token words.
- `allowed_scenarios` can restrict a prompt pool to a curated scenario list.
- `require_participant_a=True` can be used when Study 2/3 assignment requires a
  participant marker before generation.

Example:

```python
from afpt.data_prep import PromptAcceptanceCriteria, accepted_prompts

criteria = PromptAcceptanceCriteria(
    min_words=4,
    max_words=120,
    allowed_scenarios=frozenset({"research_planning", "analysis"}),
)
ready_rows = accepted_prompts(candidate_rows, criteria=criteria)
```

The returned rows can then be passed to the JSONL writer in `src/afpt/io.py`
and validated with `PromptRecord` / `validate_rows`.
