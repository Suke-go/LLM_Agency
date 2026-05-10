"""Create Study 2 proxy-score tables from CSV or generated response JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from afpt.analysis_tables import DESCRIPTIVE_METRICS, aggregate_scores, score_and_aggregate_csv, score_jsonl, write_csv_rows  # noqa: E402
from afpt.data_contracts import GenerationRecord  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score Study 2 responses with proxy metrics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "This command emits raw proxy columns only. Length residualization "
            "and length-matched subsets are downstream analysis steps documented "
            "in docs/analysis_plan.md."
        ),
    )
    parser.add_argument("input_path", help="Input CSV or generated response JSONL.")
    parser.add_argument("output_path", nargs="?", help="Scored CSV output path.")
    parser.add_argument("--output-dir", default="analysis_outputs/study2")
    parser.add_argument("--text-column")
    parser.add_argument("--group-columns", nargs="*", default=[])
    parser.add_argument("--score-prefix", default="")
    parser.add_argument("--aggregate-output-csv")
    parser.add_argument("--jsonl", action="store_true", help="Treat input as GenerationRecord JSONL.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    input_path = Path(args.input_path)
    output_path = Path(args.output_path) if args.output_path else Path(args.output_dir) / "study2_scored.csv"
    aggregate_path = (
        Path(args.aggregate_output_csv)
        if args.aggregate_output_csv
        else (Path(args.output_dir) / "study2_aggregate.csv" if args.group_columns else None)
    )

    if args.jsonl or input_path.suffix.lower() == ".jsonl":
        scored = score_jsonl(
            input_path,
            output_path,
            text_column=args.text_column or "response_text",
            score_prefix=args.score_prefix,
            validate_schema=GenerationRecord,
        )
        print(f"Wrote {len(scored)} scored rows to {output_path}")
        if aggregate_path and args.group_columns:
            metric_columns = tuple(f"{args.score_prefix}{metric}" for metric in DESCRIPTIVE_METRICS)
            aggregated = aggregate_scores(scored, args.group_columns, metric_columns=metric_columns)
            write_csv_rows(aggregate_path, aggregated)
            print(f"Wrote {len(aggregated)} aggregate rows to {aggregate_path}")
        return 0

    scored, aggregated = score_and_aggregate_csv(
        input_path,
        output_path,
        aggregate_path,
        text_column=args.text_column,
        group_columns=args.group_columns,
        score_prefix=args.score_prefix,
    )
    print(f"Wrote {len(scored)} scored rows to {output_path}")
    if aggregate_path:
        print(f"Wrote {len(aggregated)} aggregate rows to {aggregate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
