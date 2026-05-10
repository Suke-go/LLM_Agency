# Contributing

This repository is designed for human-agent collaboration on AF-PT experiments.
Use issues for task assignment, pull requests for reviewable changes, and the
QA gates below before merging.

## Working Rules

- Do not commit model weights, checkpoints, raw participant data, or GPU caches.
- Keep GPU outputs under ignored `artifacts/` unless a small schema example is
  explicitly intended for Git.
- Keep model downloads on the GPU machine, outside this repository.
- Update `docs/artifact_contract.md` and tests together when changing schemas.
- Prefer small pull requests scoped to one study phase or one module.

## Local Checks

```bash
python -m pip install -e ".[dev,analysis]"
python -m pytest -q
python scripts/check_artifacts.py
```

Before sending work to the GPU machine:

```bash
python scripts/check_artifacts.py --preflight
```

After GPU artifacts return:

```bash
python scripts/check_artifacts.py --strict
```

## Branch Naming

- `data/study1-triads-*`
- `gpu/study1-extraction-*`
- `intervention/afpt-*`
- `analysis/study2-*`
- `docs/*`

## Review Focus

Reviews should prioritize schema compatibility, reproducibility, leakage/PII
risk, whether outputs are analysis-ready, and whether the change preserves the
no-model-weight-update design.
