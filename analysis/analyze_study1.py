"""Study 1 CSV scoring/preprocessing entrypoint.

Study 1 may later depend on hidden-state artifacts, but this script provides the
same CPU-side proxy scoring table shape as Studies 2/3 when response CSVs exist.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from afpt.analysis_tables import score_and_aggregate_csv  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score Study 1 response CSV with proxy metrics.")
    parser.add_argument("input_csv")
    parser.add_argument("--output-dir", default="analysis_outputs/study1")
    parser.add_argument("--text-column")
    parser.add_argument("--group-columns", nargs="*", default=[])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    scored_path = output_dir / "study1_scored.csv"
    aggregate_path = output_dir / "study1_aggregate.csv" if args.group_columns else None
    scored, aggregated = score_and_aggregate_csv(
        args.input_csv,
        scored_path,
        aggregate_path,
        text_column=args.text_column,
        group_columns=args.group_columns,
    )
    print(f"Wrote {len(scored)} scored rows to {scored_path}")
    if aggregate_path:
        print(f"Wrote {len(aggregated)} aggregate rows to {aggregate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
