"""Command-line entry point for AF-PT CPU-side tasks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .assignment import assign_responses_to_raters
from .data_contracts import (
    GenerationRecord,
    HiddenStateSummaryRecord,
    PromptRecord,
    TriadRecord,
    validate_rows,
)
from .io import build_manifest, read_jsonl, write_json, write_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="afpt")
    subparsers = parser.add_subparsers(dest="command", required=True)

    triads = subparsers.add_parser("validate-triads", help="Validate Study 1 triad JSONL.")
    triads.add_argument("path")

    prompts = subparsers.add_parser("validate-prompts", help="Validate Study 2/3 prompt JSONL.")
    prompts.add_argument("path")

    generations = subparsers.add_parser(
        "validate-generations", help="Validate generated response JSONL."
    )
    generations.add_argument("path")

    hidden = subparsers.add_parser(
        "validate-hidden-states", help="Validate hidden-state summary JSONL."
    )
    hidden.add_argument("path")

    manifest = subparsers.add_parser("make-manifest", help="Hash files for reproducibility.")
    manifest.add_argument("paths", nargs="+")
    manifest.add_argument("-o", "--output", required=True)

    assign = subparsers.add_parser("assign-study3", help="Create blinded Study 3 assignments.")
    assign.add_argument("generations_jsonl")
    assign.add_argument("--raters", type=int, required=True)
    assign.add_argument("--ratings-per-response", type=int, default=3)
    assign.add_argument("--responses-per-rater", type=int, default=16)
    assign.add_argument("--seed", type=int, default=20260510)
    assign.add_argument("-o", "--output", required=True)

    args = parser.parse_args(argv)

    try:
        if args.command == "validate-triads":
            records = validate_rows(read_jsonl(args.path), TriadRecord)
            print(f"validated {len(records)} triads from {args.path}")
            return 0

        if args.command == "validate-prompts":
            records = validate_rows(read_jsonl(args.path), PromptRecord)
            print(f"validated {len(records)} prompts from {args.path}")
            return 0

        if args.command == "validate-generations":
            records = validate_rows(read_jsonl(args.path), GenerationRecord)
            failed = sum(1 for record in records if record.generation_status != "ok")
            print(f"validated {len(records)} generations from {args.path}; non-ok={failed}")
            return 0

        if args.command == "validate-hidden-states":
            records = validate_rows(read_jsonl(args.path), HiddenStateSummaryRecord)
            print(f"validated {len(records)} hidden-state summaries from {args.path}")
            return 0

        if args.command == "make-manifest":
            output = Path(args.output)
            write_json(output, build_manifest(args.paths))
            print(f"wrote manifest to {output}")
            return 0

        if args.command == "assign-study3":
            rows = read_jsonl(args.generations_jsonl)
            validate_rows(rows, GenerationRecord)
            assignments = assign_responses_to_raters(
                rows,
                [f"rater_{idx:04d}" for idx in range(1, args.raters + 1)],
                ratings_per_response=args.ratings_per_response,
                responses_per_rater=args.responses_per_rater,
                seed=args.seed,
            )
            write_jsonl(args.output, [assignment.to_row() for assignment in assignments])
            print(f"wrote {len(assignments)} assignments to {args.output}")
            return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"afpt: {exc}", file=sys.stderr)
        return 2

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
