# QA Status

This repository uses `scripts/check_artifacts.py` as a two-level quality gate.

## Default Gate

Run:

```powershell
python scripts/check_artifacts.py
```

Default mode is intended for pre-GPU development. It checks that the package contract files exist and that model weights/checkpoints are not present in the package tree. Missing `data/` or `artifacts/` is reported as a warning, not a failure.

## Strict GPU Acceptance Gate

Run after GPU artifacts have been returned:

```powershell
python scripts/check_artifacts.py --strict
```

Strict mode requires:

- `artifacts/manifest.json` exists.
- Hidden-state summary JSONL exists under `artifacts/hidden_states/` and validates against `HiddenStateSummaryRecord`.
- The manifest matches the current `afpt.io.build_manifest` shape: top-level `files` list and `file_count`.
- Every manifest entry has relative `path`, integer `bytes`, and lowercase SHA-256 `sha256`.
- Manifest file size and hash values match the files on disk.
- Generated response JSONL exists under `artifacts/generations/`.
- Generated response rows validate against `src/afpt/data_contracts.py::GenerationRecord`.
- Generated response JSONL files are included in the manifest.
- No model weights/checkpoints are present in the package tree.

## GPU Preflight Gate

Run before sending a package to the GPU machine:

```powershell
python scripts/check_artifacts.py --preflight
```

Preflight mode requires:

- `data/validated/triads_main.jsonl`
- `data/validated/study2_prompts.jsonl`
- `data/validated/study3_prompts_selected.jsonl`

This intentionally fails in a scaffold-only checkout until validated study data
has been prepared.

## Minimal Verification Without Pytest

If `pytest` is not installed, the minimum syntax-level check is:

```powershell
python -m py_compile scripts/check_artifacts.py tests/test_repository_contract.py
python scripts/check_artifacts.py
```

The first command confirms the QA gate and repository-contract tests are importable Python. The second command confirms the non-strict gate can run in a pre-GPU checkout.

Full test verification requires the development extra:

```powershell
python -m pip install -e .[dev]
python -m pytest -q
```
