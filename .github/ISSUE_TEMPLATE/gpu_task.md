---
name: GPU task
about: Run hidden-state extraction or generation on the GPU host
labels: gpu
---

## Goal

## Model

- model id:
- revision:
- GPU:
- CUDA/PyTorch/Transformers:

## Inputs

## Outputs

## Validation

```bash
python -m afpt.cli validate-hidden-states artifacts/hidden_states/hidden_state_summary.jsonl
python -m afpt.cli validate-generations artifacts/generations/smoke.jsonl
python scripts/check_artifacts.py --strict
```

## Definition of Done

- [ ] Model revision recorded
- [ ] Returned JSONL validates
- [ ] Manifest produced
- [ ] No weights/caches committed
