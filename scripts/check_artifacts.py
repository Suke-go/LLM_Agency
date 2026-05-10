"""Repository and GPU artifact acceptance checks for AF-PT."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


PACKAGE_REQUIRED_PATHS = (
    "configs/model.yaml",
    "configs/generation.yaml",
    "configs/intervention.yaml",
    "docs/design.md",
    "src/afpt/data_contracts.py",
    "src/afpt/io.py",
    "tests",
)
FORBIDDEN_SUFFIXES = {".bin", ".ckpt", ".gguf", ".h5", ".onnx", ".pt", ".pth", ".safetensors"}
IGNORED_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
MANIFEST_PATH = Path("artifacts") / "manifest.json"
GENERATION_ROOT = Path("artifacts") / "generations"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class Check:
    name: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.errors


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def iter_repo_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if any(part in IGNORED_DIR_NAMES for part in parts):
            continue
        if len(parts) >= 2 and parts[0] == "references" and parts[1] == "repos":
            continue
        if path.is_file():
            yield path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            value = json.loads(text)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
            rows.append(value)
    return rows


def check_package_contract(root: Path) -> Check:
    missing = [path for path in PACKAGE_REQUIRED_PATHS if not (root / path).exists()]
    return Check(
        "package contract",
        tuple(f"missing required path: {path}" for path in missing),
    )


def check_no_model_weights(root: Path) -> Check:
    forbidden = sorted(
        path for path in iter_repo_files(root) if path.suffix.lower() in FORBIDDEN_SUFFIXES
    )
    errors = [f"model weight or checkpoint must not be in package tree: {relative(path, root)}" for path in forbidden[:50]]
    if len(forbidden) > 50:
        errors.append(f"... and {len(forbidden) - 50} more forbidden files")
    return Check("no model weights", tuple(errors))


def check_gpu_artifacts_optional(root: Path) -> Check:
    warnings: list[str] = []
    if not (root / "data").exists():
        warnings.append("data/ is absent; allowed before data handoff. Use --strict for GPU acceptance.")
    if not (root / "artifacts").exists():
        warnings.append("artifacts/ is absent; allowed before GPU return. Use --strict for GPU acceptance.")
    return Check("gpu artifacts optional", warnings=tuple(warnings))


def manifest_entry_path(root: Path, raw_path: Any) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return None
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


def check_manifest(root: Path) -> Check:
    manifest = root / MANIFEST_PATH
    if not manifest.is_file():
        return Check("artifact manifest", (f"missing {MANIFEST_PATH.as_posix()}",))

    errors: list[str] = []
    try:
        value = read_json(manifest)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return Check("artifact manifest", (f"{MANIFEST_PATH.as_posix()} is not valid JSON: {exc}",))

    if not isinstance(value, dict):
        return Check("artifact manifest", (f"{MANIFEST_PATH.as_posix()} must be a JSON object",))

    files = value.get("files")
    file_count = value.get("file_count")
    if not isinstance(files, list) or not files:
        errors.append(f"{MANIFEST_PATH.as_posix()} field files must be a non-empty list")
        files = []
    if not isinstance(file_count, int):
        errors.append(f"{MANIFEST_PATH.as_posix()} field file_count must be an integer")
    elif isinstance(files, list) and file_count != len(files):
        errors.append(f"{MANIFEST_PATH.as_posix()} file_count does not match files length")

    seen_paths: set[str] = set()
    for index, entry in enumerate(files):
        prefix = f"{MANIFEST_PATH.as_posix()} files[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue

        raw_path = entry.get("path")
        artifact_path = manifest_entry_path(root, raw_path)
        if artifact_path is None:
            errors.append(f"{prefix}.path must be a relative path inside the repository")
            continue

        normalized = Path(raw_path).as_posix()
        if normalized in seen_paths:
            errors.append(f"{prefix}.path duplicates {normalized}")
        seen_paths.add(normalized)

        if not artifact_path.is_file():
            errors.append(f"{prefix}.path does not exist: {normalized}")
            continue
        if artifact_path.resolve() == manifest.resolve():
            errors.append(f"{prefix}.path must not point to the manifest itself")

        bytes_value = entry.get("bytes")
        if not isinstance(bytes_value, int) or bytes_value < 0:
            errors.append(f"{prefix}.bytes must be a non-negative integer")
        elif artifact_path.stat().st_size != bytes_value:
            errors.append(f"{prefix}.bytes does not match file size for {normalized}")

        sha256 = entry.get("sha256")
        if not isinstance(sha256, str) or not SHA256_RE.fullmatch(sha256):
            errors.append(f"{prefix}.sha256 must be 64 lowercase hex characters")
        elif file_sha256(artifact_path) != sha256:
            errors.append(f"{prefix}.sha256 does not match file contents for {normalized}")

    return Check("artifact manifest", tuple(errors))


def discover_generation_files(root: Path) -> list[Path]:
    generation_root = root / GENERATION_ROOT
    if generation_root.is_dir():
        return sorted(generation_root.rglob("*.jsonl"))
    artifacts = root / "artifacts"
    if artifacts.is_dir():
        return sorted(path for path in artifacts.rglob("*.jsonl") if "generation" in path.as_posix().lower())
    return []


def generation_validator(root: Path) -> Callable[[list[dict[str, Any]]], None]:
    contract_path = root / "src" / "afpt" / "data_contracts.py"
    spec = importlib.util.spec_from_file_location(
        f"_afpt_data_contracts_{abs(hash(root))}",
        contract_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {contract_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    GenerationRecord = module.GenerationRecord
    validate_rows = module.validate_rows

    def validate(rows: list[dict[str, Any]]) -> None:
        validate_rows(rows, GenerationRecord)

    return validate


def hidden_state_validator(root: Path) -> Callable[[list[dict[str, Any]]], None]:
    contract_path = root / "src" / "afpt" / "data_contracts.py"
    spec = importlib.util.spec_from_file_location(
        f"_afpt_hidden_contracts_{abs(hash((root, 'hidden')))}",
        contract_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {contract_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    HiddenStateSummaryRecord = module.HiddenStateSummaryRecord
    validate_rows = module.validate_rows

    def validate(rows: list[dict[str, Any]]) -> None:
        validate_rows(rows, HiddenStateSummaryRecord)

    return validate


def check_generation_schema(root: Path) -> Check:
    generation_files = discover_generation_files(root)
    if not generation_files:
        return Check("generation schema", ("missing generated response JSONL under artifacts/generations/",))

    errors: list[str] = []
    try:
        validate = generation_validator(root)
    except Exception as exc:  # pragma: no cover - import failure path is environment dependent.
        return Check("generation schema", (f"could not import afpt generation validator: {exc}",))

    for path in generation_files:
        try:
            rows = read_jsonl(path)
            if not rows:
                errors.append(f"{relative(path, root)} is empty")
                continue
            validate(rows)
        except Exception as exc:
            errors.append(f"{relative(path, root)} violates GenerationRecord schema: {exc}")

    return Check("generation schema", tuple(errors))


def discover_hidden_summary_files(root: Path) -> list[Path]:
    hidden_root = root / "artifacts" / "hidden_states"
    if hidden_root.is_dir():
        return sorted(hidden_root.rglob("*summary*.jsonl"))
    artifacts = root / "artifacts"
    if artifacts.is_dir():
        return sorted(
            path
            for path in artifacts.rglob("*.jsonl")
            if "hidden" in path.as_posix().lower() and "summary" in path.name.lower()
        )
    return []


def check_hidden_state_schema(root: Path) -> Check:
    hidden_files = discover_hidden_summary_files(root)
    if not hidden_files:
        return Check("hidden-state schema", ("missing hidden-state summary JSONL under artifacts/hidden_states/",))

    errors: list[str] = []
    try:
        validate = hidden_state_validator(root)
    except Exception as exc:  # pragma: no cover
        return Check("hidden-state schema", (f"could not import hidden-state validator: {exc}",))

    for path in hidden_files:
        try:
            rows = read_jsonl(path)
            if not rows:
                errors.append(f"{relative(path, root)} is empty")
                continue
            validate(rows)
        except Exception as exc:
            errors.append(f"{relative(path, root)} violates HiddenStateSummaryRecord schema: {exc}")
    return Check("hidden-state schema", tuple(errors))


def check_manifest_covers_generations(root: Path) -> Check:
    manifest = root / MANIFEST_PATH
    generation_files = discover_generation_files(root)
    if not manifest.is_file() or not generation_files:
        return Check("manifest covers generations")

    try:
        value = read_json(manifest)
    except Exception:
        return Check("manifest covers generations")

    files = value.get("files") if isinstance(value, dict) else None
    if not isinstance(files, list):
        return Check("manifest covers generations")

    manifest_paths = {
        Path(entry.get("path")).as_posix()
        for entry in files
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }
    missing = [
        relative(path, root)
        for path in generation_files
        if relative(path, root) not in manifest_paths
    ]
    return Check(
        "manifest covers generations",
        tuple(f"generation file missing from manifest: {path}" for path in missing),
    )


def check_preflight_inputs(root: Path) -> Check:
    required = [
        Path("data/validated/triads_main.jsonl"),
        Path("data/validated/study2_prompts.jsonl"),
        Path("data/validated/study3_prompts_selected.jsonl"),
    ]
    missing = [path.as_posix() for path in required if not (root / path).is_file()]
    return Check(
        "gpu preflight inputs",
        tuple(f"missing validated GPU input: {path}" for path in missing),
    )


def run_checks(root: Path, *, strict: bool = False, preflight: bool = False) -> list[Check]:
    root = root.resolve()
    checks = [
        check_package_contract(root),
        check_no_model_weights(root),
    ]
    if preflight:
        checks.append(check_preflight_inputs(root))
    if strict:
        checks.extend(
            [
                check_manifest(root),
                check_hidden_state_schema(root),
                check_generation_schema(root),
                check_manifest_covers_generations(root),
            ]
        )
    else:
        checks.append(check_gpu_artifacts_optional(root))
    return checks


def print_checks(checks: Iterable[Check]) -> None:
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}")
        for error in check.errors:
            print(f"  - {error}")
        for warning in check.warnings:
            print(f"  - warning: {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root to check.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require returned GPU artifacts: manifest, generation JSONL schema, and no weights.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Require validated input files before sending a package to the GPU host.",
    )
    args = parser.parse_args(argv)

    checks = run_checks(Path(args.root), strict=args.strict, preflight=args.preflight)
    print_checks(checks)
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
