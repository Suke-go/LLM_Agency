"""CSV preprocessing helpers for AFPT study analysis.

This module keeps Study 2/3 preprocessing lightweight: append lexicon/proxy
scores, write flat CSV tables, and optionally aggregate by design columns.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence

from .scoring import COUNT_METRICS, score_rows


DEFAULT_TEXT_COLUMNS = (
    "response_text",
    "response",
    "assistant_response",
    "model_response",
    "completion",
    "answer",
    "message",
    "text",
    "output",
)

DESCRIPTIVE_METRICS = (
    *COUNT_METRICS,
    *(f"{metric}_per_100w" for metric in COUNT_METRICS),
    "length",
    "sentence_count",
    "char_count",
    "mean_sentence_length",
)

PROXY_SCORE_COLUMNS = DESCRIPTIVE_METRICS

DEFAULT_HUMAN_RATING_COLUMNS = (
    "response_id",
    "rater",
    "rating",
    "condition",
    "scenario",
)

DEFAULT_NUMERIC_RATING_COLUMNS = ("rating",)


def add_proxy_scores(
    rows: Iterable[Mapping[str, object]],
    *,
    text_column: str = "response_text",
    prefix: str = "",
) -> list[dict[str, object]]:
    """Compatibility helper used by existing Study 2 JSONL tooling."""

    return score_rows(rows, text_column=text_column, prefix=prefix)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a CSV header row.")
        return list(reader)


def read_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object.")
            rows.append(value)
    return rows


def write_csv(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Write rows to CSV while preserving first-seen column order."""

    write_csv_rows(path, list(rows))


def write_csv_rows(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames(rows)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def detect_text_column(
    rows: Sequence[Mapping[str, object]],
    candidates: Sequence[str] = DEFAULT_TEXT_COLUMNS,
) -> str:
    if not rows:
        raise ValueError("Cannot detect a text column from an empty CSV.")

    columns = set(rows[0].keys())
    for candidate in candidates:
        if candidate in columns:
            return candidate

    raise ValueError(
        "Could not detect a response text column. Pass --text-column explicitly. "
        f"Available columns: {', '.join(rows[0].keys())}"
    )


def validate_required_columns(
    rows: Sequence[Mapping[str, object]],
    required_columns: Sequence[str],
    *,
    table_name: str = "table",
) -> None:
    if not rows:
        raise ValueError(f"{table_name} has no rows.")
    available = set(rows[0].keys())
    missing = [column for column in required_columns if column not in available]
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {', '.join(missing)}. "
            f"Available columns: {', '.join(rows[0].keys())}"
        )


def validate_human_rating_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    required_columns: Sequence[str] = DEFAULT_HUMAN_RATING_COLUMNS,
    numeric_columns: Sequence[str] = DEFAULT_NUMERIC_RATING_COLUMNS,
    rating_min: float | None = None,
    rating_max: float | None = None,
) -> list[str]:
    """Return lightweight validation errors for Study 3 human rating tables."""

    if not rows:
        return ["human rating table has no rows"]

    errors: list[str] = []
    try:
        validate_required_columns(rows, required_columns, table_name="human rating table")
    except ValueError as exc:
        return [str(exc)]

    seen_pairs: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=2):
        for column in required_columns:
            if str(row.get(column, "")).strip() == "":
                errors.append(f"row {index}: {column} is empty")

        response_id = str(row.get("response_id", "")).strip()
        rater = str(row.get("rater", "")).strip()
        if response_id and rater:
            pair = (response_id, rater)
            if pair in seen_pairs:
                errors.append(f"row {index}: duplicate response_id/rater pair {response_id}/{rater}")
            seen_pairs.add(pair)

        for column in numeric_columns:
            raw_value = row.get(column, "")
            value = _to_float(raw_value)
            if value is None:
                errors.append(f"row {index}: {column} must be numeric")
                continue
            if rating_min is not None and value < rating_min:
                errors.append(f"row {index}: {column} is below {rating_min}")
            if rating_max is not None and value > rating_max:
                errors.append(f"row {index}: {column} is above {rating_max}")
    return errors


def score_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    text_column: str | None = None,
    score_prefix: str = "",
    include_rates: bool = True,
) -> list[dict[str, object]]:
    rows = read_csv_rows(input_path)
    if not rows:
        write_csv_rows(output_path, [])
        return []
    column = text_column or detect_text_column(rows)
    scored = score_rows(rows, column, prefix=score_prefix, include_rates=include_rates)
    write_csv_rows(output_path, scored)
    return scored


def score_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    text_column: str = "response_text",
    score_prefix: str = "",
    validate_schema: type | None = None,
) -> list[dict[str, object]]:
    rows = read_jsonl_rows(input_path)
    if validate_schema is not None:
        from .data_contracts import validate_rows

        validate_rows(rows, validate_schema)
    scored = add_proxy_scores(rows, text_column=text_column, prefix=score_prefix)
    write_csv_rows(output_path, scored)
    return scored


def aggregate_scores(
    rows: Sequence[Mapping[str, object]],
    group_columns: Sequence[str],
    *,
    metric_columns: Sequence[str] = DESCRIPTIVE_METRICS,
) -> list[dict[str, object]]:
    if not rows:
        return []
    for column in group_columns:
        if column not in rows[0]:
            raise ValueError(f"Group column not found: {column}")

    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(column, "") for column in group_columns)].append(row)

    summaries: list[dict[str, object]] = []
    for key, group_rows in sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])):
        summary: dict[str, object] = {column: value for column, value in zip(group_columns, key)}
        summary["n"] = len(group_rows)
        for metric in metric_columns:
            values = [_to_float(row.get(metric)) for row in group_rows]
            values = [value for value in values if value is not None]
            if not values:
                continue
            summary[f"{metric}_mean"] = round(mean(values), 6)
            summary[f"{metric}_sd"] = round(stdev(values), 6) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def score_and_aggregate_csv(
    input_path: str | Path,
    scored_output_path: str | Path,
    aggregate_output_path: str | Path | None = None,
    *,
    text_column: str | None = None,
    group_columns: Sequence[str] = (),
    score_prefix: str = "",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    scored = score_csv(
        input_path,
        scored_output_path,
        text_column=text_column,
        score_prefix=score_prefix,
    )
    aggregate_rows: list[dict[str, object]] = []
    if aggregate_output_path and group_columns:
        metric_columns = tuple(f"{score_prefix}{metric}" for metric in DESCRIPTIVE_METRICS)
        aggregate_rows = aggregate_scores(scored, group_columns, metric_columns=metric_columns)
        write_csv_rows(aggregate_output_path, aggregate_rows)
    return scored, aggregate_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score and aggregate AFPT study CSV files.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score_parser = subparsers.add_parser("score", help="Append proxy scores to a CSV.")
    score_parser.add_argument("input_csv")
    score_parser.add_argument("output_csv")
    score_parser.add_argument("--text-column")
    score_parser.add_argument("--score-prefix", default="")

    aggregate_parser = subparsers.add_parser("aggregate", help="Aggregate a scored CSV.")
    aggregate_parser.add_argument("input_csv")
    aggregate_parser.add_argument("output_csv")
    aggregate_parser.add_argument("--group-columns", nargs="+", required=True)

    ratings_parser = subparsers.add_parser("validate-ratings", help="Validate a human rating CSV.")
    ratings_parser.add_argument("input_csv")
    ratings_parser.add_argument("--required-columns", nargs="*", default=list(DEFAULT_HUMAN_RATING_COLUMNS))
    ratings_parser.add_argument("--numeric-columns", nargs="*", default=list(DEFAULT_NUMERIC_RATING_COLUMNS))
    ratings_parser.add_argument("--rating-min", type=float)
    ratings_parser.add_argument("--rating-max", type=float)

    study_parser = subparsers.add_parser("study", help="Score a CSV and optionally aggregate it.")
    study_parser.add_argument("input_csv")
    study_parser.add_argument("scored_output_csv")
    study_parser.add_argument("--aggregate-output-csv")
    study_parser.add_argument("--text-column")
    study_parser.add_argument("--group-columns", nargs="*", default=[])
    study_parser.add_argument("--score-prefix", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "score":
        rows = score_csv(
            args.input_csv,
            args.output_csv,
            text_column=args.text_column,
            score_prefix=args.score_prefix,
        )
        print(f"Wrote {len(rows)} scored rows to {args.output_csv}")
        return 0

    if args.command == "aggregate":
        rows = read_csv_rows(args.input_csv)
        aggregated = aggregate_scores(rows, args.group_columns)
        write_csv_rows(args.output_csv, aggregated)
        print(f"Wrote {len(aggregated)} aggregate rows to {args.output_csv}")
        return 0

    if args.command == "validate-ratings":
        rows = read_csv_rows(args.input_csv)
        errors = validate_human_rating_rows(
            rows,
            required_columns=args.required_columns,
            numeric_columns=args.numeric_columns,
            rating_min=args.rating_min,
            rating_max=args.rating_max,
        )
        if errors:
            for error in errors:
                print(error)
            return 1
        print(f"Validated {len(rows)} human rating rows from {args.input_csv}")
        return 0

    scored, aggregated = score_and_aggregate_csv(
        args.input_csv,
        args.scored_output_csv,
        args.aggregate_output_csv,
        text_column=args.text_column,
        group_columns=args.group_columns,
        score_prefix=args.score_prefix,
    )
    print(f"Wrote {len(scored)} scored rows to {args.scored_output_csv}")
    if args.aggregate_output_csv:
        print(f"Wrote {len(aggregated)} aggregate rows to {args.aggregate_output_csv}")
    return 0


def _fieldnames(rows: Sequence[Mapping[str, object]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    return fieldnames


def _to_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
