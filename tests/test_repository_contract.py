from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER_PATH = ROOT / "scripts" / "check_artifacts.py"

spec = importlib.util.spec_from_file_location("check_artifacts", CHECKER_PATH)
assert spec is not None and spec.loader is not None
check_artifacts = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = check_artifacts
spec.loader.exec_module(check_artifacts)


def write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_minimal_repo(root: Path) -> None:
    for relative in [
        "configs/model.yaml",
        "configs/generation.yaml",
        "configs/intervention.yaml",
        "docs/design.md",
        "src/afpt/io.py",
        "tests/.keep",
    ]:
        write(root / relative, "ok\n")

    write(root / "src/afpt/__init__.py", "")
    write(
        root / "src/afpt/data_contracts.py",
        """
class GenerationRecord:
    pass


class HiddenStateSummaryRecord:
    pass


def validate_rows(rows, schema):
    if schema is GenerationRecord:
        required = {
            "response_id",
            "prompt_id",
            "scenario",
            "condition",
            "intervention_type",
            "target",
            "model_name",
            "seed",
            "temperature",
            "top_p",
            "max_new_tokens",
            "response_text",
            "token_length",
            "generation_status",
        }
    else:
        required = {
            "triad_id",
            "condition",
            "layer",
            "pooling",
            "vector_path",
            "token_length",
            "model_name",
        }
    for index, row in enumerate(rows, start=1):
        missing = sorted(required - set(row))
        if missing:
            raise ValueError(f"line {index}: missing {missing}")
    return rows
""".lstrip(),
    )


def assert_all_pass(checks) -> None:
    failures = [error for check in checks for error in check.errors]
    assert not failures, "\n".join(failures)


def test_current_repository_has_required_contract_files() -> None:
    checks = check_artifacts.run_checks(ROOT, strict=False)
    package = next(check for check in checks if check.name == "package contract")
    assert package.passed, "\n".join(package.errors)


def test_non_strict_allows_missing_data_and_artifacts(tmp_path: Path) -> None:
    make_minimal_repo(tmp_path)

    checks = check_artifacts.run_checks(tmp_path, strict=False)

    assert_all_pass(checks)
    optional = next(check for check in checks if check.name == "gpu artifacts optional")
    assert optional.warnings


def test_strict_requires_returned_gpu_artifacts(tmp_path: Path) -> None:
    make_minimal_repo(tmp_path)

    checks = check_artifacts.run_checks(tmp_path, strict=True)

    errors = [error for check in checks for error in check.errors]
    assert any("missing artifacts/manifest.json" in error for error in errors)
    assert any("missing hidden-state summary JSONL" in error for error in errors)
    assert any("missing generated response JSONL" in error for error in errors)


def test_strict_accepts_manifested_generation_jsonl(tmp_path: Path) -> None:
    make_minimal_repo(tmp_path)
    generation_path = tmp_path / "artifacts/generations/study2.jsonl"
    row = {
        "response_id": "r1",
        "prompt_id": "p1",
        "scenario": "research_planning",
        "condition": "afpt_proactive",
        "intervention_type": "afpt",
        "target": "proactive",
        "model_name": "test-model",
        "seed": 101,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 256,
        "response_text": "Start with the evaluation.",
        "token_length": 5,
        "generation_status": "ok",
    }
    write(generation_path, json.dumps(row, sort_keys=True) + "\n")
    hidden_path = tmp_path / "artifacts/hidden_states/hidden_state_summary.jsonl"
    hidden_row = {
        "triad_id": "t1",
        "condition": "agent",
        "layer": 12,
        "pooling": "last_token",
        "vector_path": "artifacts/hidden_states/vectors/t1_agent_layer12.npy",
        "token_length": 20,
        "model_name": "test-model",
    }
    write(hidden_path, json.dumps(hidden_row, sort_keys=True) + "\n")

    manifest = {
        "file_count": 2,
        "files": [
            {
                "path": "artifacts/generations/study2.jsonl",
                "bytes": generation_path.stat().st_size,
                "sha256": check_artifacts.file_sha256(generation_path),
            },
            {
                "path": "artifacts/hidden_states/hidden_state_summary.jsonl",
                "bytes": hidden_path.stat().st_size,
                "sha256": check_artifacts.file_sha256(hidden_path),
            },
        ],
    }
    write(tmp_path / "artifacts/manifest.json", json.dumps(manifest, sort_keys=True))

    checks = check_artifacts.run_checks(tmp_path, strict=True)

    assert_all_pass(checks)


def test_gitignore_excludes_model_weight_suffixes() -> None:
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")

    for suffix in ["*.safetensors", "*.pt", "*.bin"]:
        assert suffix in text
