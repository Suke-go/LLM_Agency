# Agency-Frame Plane Tilt

This repository prepares the AF-PT experiment pipeline up to the point where a
separate GPU machine runs hidden-state extraction and generation. It does not
download model weights.

The core contract is:

1. Define validated triads, prompts, configs, and intervention settings here.
2. Send `configs/`, `data/validated/`, and selected `artifacts/planes/` to a GPU
   machine.
3. Receive JSONL/NPZ artifacts back under `artifacts/`.
4. Run CPU-side scoring, diagnostics, and analysis table preparation here.

## Quick Start

```bash
python -m pip install -e .[dev]
pytest
python -m afpt.cli --help
```

Validate Study 1 triads:

```bash
python -m afpt.cli validate-triads data/validated/triads_pilot.jsonl
```

Validate generated responses:

```bash
python -m afpt.cli validate-generations artifacts/generations/study2.jsonl
```

For a local smoke test before editable install, set `PYTHONPATH=src` and validate
the template files:

```bash
PYTHONPATH=src python -m afpt.cli validate-triads data/templates/triad_example.jsonl
PYTHONPATH=src python -m afpt.cli validate-prompts data/templates/study2_prompt_example.jsonl
PYTHONPATH=src python -m afpt.cli validate-hidden-states data/templates/hidden_state_summary_example.jsonl
PYTHONPATH=src python -m afpt.cli validate-generations data/templates/generation_example.jsonl
```

Create a reproducibility manifest:

```bash
python -m afpt.cli make-manifest configs data/validated artifacts/planes \
  --output artifacts/manifest.json
```

Run QA gates:

```bash
python scripts/check_artifacts.py
python scripts/check_artifacts.py --preflight   # before GPU handoff; fails until validated data exists
python scripts/check_artifacts.py --strict      # after GPU artifacts return
```

## GPU Boundary

The scripts in `scripts/` are runner stubs for the GPU machine. They use delayed
imports for `torch` and `transformers`, so the CPU-side tests can run without
model dependencies. The GPU machine is responsible for producing hidden-state
summaries and generated responses in the schemas documented in `docs/design.md`.
See `docs/artifact_contract.md` for concrete artifact schemas and
`docs/gpu_handoff.md` for the GPU input/output boundary.

## Reference Repos

Local clones under `references/repos/` are ignored by Git. They are scratch
references only. Keep implementation decisions in this repository explicit
instead of importing those repos directly.
