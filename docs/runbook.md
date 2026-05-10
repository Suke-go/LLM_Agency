# Runbook

## Local CPU Workstation

1. Edit configs and data schemas.
2. Validate triads and prompts.
3. Run unit tests.
4. Package `configs/`, `data/validated/`, and any `artifacts/planes/` for the
   GPU machine.

```bash
python -m pip install -e .[dev]
pytest
python -m afpt.cli validate-triads data/validated/triads_pilot.jsonl
```

## GPU Machine

1. Install with GPU extras.
2. Download the selected model there.
3. Run hidden-state extraction.
4. Return hidden-state summaries; build directions and planes on the CPU side unless an explicit artifact-compatible GPU implementation is added.
5. Generate all intervention conditions.
6. Return `artifacts/generations/*.jsonl` and manifests.

```bash
python -m pip install -e .[gpu,analysis]
python scripts/gpu_extract_hidden_states.py \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --input-jsonl data/validated/triads_main.jsonl \
  --output-dir artifacts/hidden_states \
  --layers 12 13 14
python scripts/gpu_generate.py \
  --spec-json artifacts/generation_specs/study2_afpt_proactive.json \
  --output-jsonl artifacts/generations/study2_afpt_proactive.jsonl
```

## After Artifacts Return

```bash
python -m afpt.cli validate-generations artifacts/generations/study2.jsonl
python analysis/analyze_study2.py artifacts/generations/study2.jsonl outputs/tables/study2_proxy_scores.csv
```

Keep raw Prolific/Qualtrics exports under `artifacts/ratings/` or another
non-Git path.
