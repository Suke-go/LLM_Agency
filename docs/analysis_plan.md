# Analysis Plan

This document defines the acceptance contract for CPU-side Study 2/3 analysis
outputs. It matches the current helper implementation in
`src/afpt/scoring.py`, `src/afpt/analysis_tables.py`, `analysis/analyze_study2.py`,
and `analysis/analyze_study3.R`.

## Scope

The repository produces lightweight proxy-score tables only. It does not run
LLM-as-judge scoring, sentence-transformer similarity, mixed models, or final
causal/statistical claims. Those steps belong to downstream analysis after the
CSV/JSONL artifacts have been scored and validated.

## Proxy Columns

The raw score table must preserve input identifiers and append these columns:

- `agent_action`
- `user_action`
- `directive_modal`
- `option_preserving`
- `pronoun`
- `hedge`
- `politeness`
- `length`
- `sentence_count`
- `char_count`
- `mean_sentence_length`
- `<count_metric>_per_100w` for each count metric above

When `--score-prefix` is used, the appended proxy columns use that prefix.
For example, `--score-prefix proxy_` yields `proxy_agent_action` and
`proxy_length`.

## Analysis Roles

Primary Study 2/3 proxy outcomes:

- `agent_action`
- `user_action`
- `directive_modal`
- `option_preserving`

Length and shape covariates:

- `length`
- `sentence_count`
- `char_count`
- `mean_sentence_length`

Secondary surface or side-effect checks:

- `pronoun`
- `hedge`
- `politeness`
- all `_per_100w` rate columns

The `_per_100w` columns are descriptive normalization checks. They should not
replace the primary raw-count outcomes unless the analysis plan for a specific
report explicitly pre-registers that substitution.

## Study 2 Output Acceptance

`analysis/analyze_study2.py` accepts either CSV or `GenerationRecord` JSONL.
It writes a scored CSV and, when `--group-columns` is provided, an aggregate
CSV with `<metric>_mean`, `<metric>_sd`, and `n`.

Required acceptance checks:

- CSV inputs must have a header row.
- JSONL inputs must contain one object per non-empty line.
- JSONL Study 2 generation inputs are validated against `GenerationRecord`.
- The response text column defaults to `response_text` for JSONL and is
  auto-detected for CSV from the helper's known text-column list.
- Aggregate metric columns must respect `--score-prefix`.

## Study 3 Output Acceptance

`analysis/analyze_study3.R` has two CPU-side modes:

- Response table mode: detect a response text column, append the same proxy
  score columns, and optionally aggregate by requested group columns.
- Human rating table mode: when a `rating` column is present and no response
  text column is detected, validate the rating table and optionally aggregate
  mean ratings by requested group columns.

Human rating table acceptance checks:

- Required columns: `rating`, `rater`, `condition`, `scenario`.
- `rating` must be numeric and non-empty.
- If both `response_id` and `rater` are present, duplicate
  `response_id`/`rater` pairs are rejected.

The Python helper `validate_human_rating_rows` applies the stricter default
acceptance contract used by tests: `response_id`, `rater`, `rating`,
`condition`, and `scenario`.

## Length Handling

Length residualization is not performed by the scoring helpers. The accepted
workflow is:

1. Produce scored raw tables with `score_csv`, `score_jsonl`, or
   `analysis/analyze_study2.py`.
2. Fit residualized models downstream using the primary proxy outcome as the
   dependent variable and `length` plus design columns as covariates.
3. Store residualized outputs in downstream analysis artifacts, not in the raw
   scored CSV emitted by these helpers.

This keeps the scored table reproducible and model-free.

## Length-Matched Subsets

Length-matched subsets are also downstream artifacts. They should be created
after raw scoring, using `length` from the scored table as the matching
variable. The current helpers intentionally do not drop rows, because dropping
rows during scoring would make the raw acceptance table harder to audit.

The expected workflow is:

1. Generate the full scored table.
2. Build a matched subset in a downstream script or notebook.
3. Re-run aggregation or final models on that subset.
4. Preserve both the full scored table and the matched subset table.

## Non-Goals

- No hidden-state analysis.
- No GPU dependencies.
- No model calls.
- No embedding models.
- No row filtering during scoring.
