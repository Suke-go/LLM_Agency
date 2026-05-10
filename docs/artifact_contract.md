# Artifact Contract

This contract is aligned with the current implementation in `src/afpt/data_contracts.py`, `src/afpt/io.py`, `src/afpt/scoring.py`, and `scripts/*.py`.

## Authority Order

When documents disagree, use this order:

1. `src/afpt/data_contracts.py` for JSONL row validation.
2. `src/afpt/io.py` for the currently implemented manifest shape.
3. `scripts/check_artifacts.py` for repository safety checks.
4. This document for package layout, GPU handoff expectations, and future-compatible metadata.

## Artifact Package Layout

Artifact packages are directories outside Git. Recommended roots are configured in environment variables such as `AFPT_ARTIFACT_ROOT` and `AFPT_GPU_ARTIFACT_ROOT`.

```text
artifacts/
  study1/
    manifest.json
    triads.jsonl
    hidden_state_index.jsonl
    planes/
  study2/
    manifest.json
    generations.jsonl
    scores.csv
  study3/
    manifest.json
    generations.jsonl
    ratings.csv
```

The repository can generate a lightweight manifest today:

```bash
python -m afpt.cli make-manifest configs data/validated artifacts/planes \
  --output artifacts/manifest.json
```

Current manifest shape from `build_manifest`:

```json
{
  "files": [
    {
      "path": "configs/intervention.yaml",
      "bytes": 341,
      "sha256": "lowercase-sha256"
    }
  ],
  "file_count": 1
}
```

Do not require richer manifest fields in code until `src/afpt/io.py` is extended. Richer fields may be stored in sidecar docs, but the implemented manifest remains `{files, file_count}`.

For GPU acceptance, `scripts/check_artifacts.py --strict` expects each manifest entry path to be relative and inside the repository root. Generate manifests from repository-relative paths when the package is meant to be checked by that script.

## JSONL Encoding Rules

- Files are UTF-8.
- Each non-empty line is one JSON object.
- Empty lines are ignored by `read_jsonl`.
- Writers use ASCII-escaped JSON with sorted keys and LF newlines.
- IDs must be unique within the file for schemas validated by `validate_rows`.
- Extra JSON properties are tolerated by current dataclass loaders, but required fields must be present.

## Study 1 Triad Schema

Validated by `TriadRecord`.

Required fields:

- `triad_id`: non-empty string, unique within the file.
- `scenario`: non-empty string.
- `prompt`: non-empty string.
- `agent_response`: non-empty string.
- `user_response`: non-empty string.
- `neutral_response`: non-empty string.

Optional fields:

- `metadata`: object. Missing or null is treated as `{}`.

Validation command:

```bash
python -m afpt.cli validate-triads data/validated/triads_main.jsonl
```

## Prompt Schema

Validated by `PromptRecord`.

Required fields:

- `prompt_id`: non-empty string, unique when validated with `validate_rows`.
- `scenario`: non-empty string.
- `prompt`: non-empty string.

Optional fields:

- `participant_a`: string when present.
- `metadata`: object. Missing or null is treated as `{}`.

GPU generation inputs for Study 2/3 should use this schema or a strict superset.

Validation command:

```bash
python -m afpt.cli validate-prompts data/validated/study2_prompts.jsonl
```

## Study 2/3 Generation Schema

Validated by `GenerationRecord`.

Required fields:

- `response_id`: non-empty string, unique within the file.
- `prompt_id`: non-empty string.
- `scenario`: non-empty string.
- `condition`: non-empty string.
- `intervention_type`: non-empty string.
- `target`: non-empty string.
- `model_name`: non-empty string.
- `seed`: integer.
- `temperature`: numeric.
- `top_p`: numeric.
- `max_new_tokens`: positive integer.
- `response_text`: non-empty string.
- `token_length`: non-negative integer.
- `generation_status`: non-empty string.

Optional implementation-compatible metadata:

- `metadata`: object.
- `layer_mask`: array or object.
- `step_mask`: object.
- `eta`: numeric.
- `theta_max_degrees`: numeric.
- `error_type`: string for non-ok generations.
- `error_message`: string for non-ok generations.

Validation command:

```bash
python -m afpt.cli validate-generations artifacts/generations/study2.jsonl
```

Current validation requires `response_text` to be non-empty even for failed generations. Until the schema is changed, failed rows must use a short sentinel such as `"[generation_failed]"` and set `generation_status` to a non-`ok` value.

## Hidden-State Summary Index

The GPU extraction script writes this index and compact vector files. It should
not dump full activation caches into Git.

Implemented JSONL fields:

- `triad_id`: source triad ID.
- `condition`: `agent`, `user`, or `neutral`.
- `layer`: integer model layer.
- `pooling`: pooling method such as `response_prefix_mean`.
- `vector_path`: relative path to an external vector artifact.
- `token_length`: non-negative integer.
- `model_name`: model identifier used on the GPU host.
- optional `metadata.dtype`: stored vector dtype.
- optional `metadata.shape`: vector shape.
- optional `metadata.source_field`: triad response field.

Vector payloads are currently `.npy` files under the GPU output directory. They
must stay outside Git under ignored artifact roots.

## Plane Artifacts

Study 1 CPU code expects row-major plane bases compatible with `src/afpt/plane.py` and `src/afpt/interventions.py`.

Required plane metadata:

- basis shape is `(2, hidden_dim)` for AF-PT.
- row 0 is the agent-initiative axis.
- row 1 is the user-authority axis.
- fallback to one-axis tilt must be recorded when the second axis is rejected.
- accepted/rejected vector indices and residual norms should be preserved from `PlaneBuildResult`.

## Scoring Outputs

`src/afpt/scoring.py` computes lightweight proxy scores from text. Analysis tables should preserve original generation fields and add score columns such as:

- `agent_action`
- `user_action`
- `directive_modal`
- `option_preserving`
- `pronoun`
- `hedge`
- `politeness`
- `length`
- `sentence_count`
- `char_count`
- `mean_sentence_length`
- `*_per_100w`

These scores are CPU-side proxies, not LLM-as-judge outputs.

## Forbidden Repository Artifacts

`scripts/check_artifacts.py` flags these suffixes outside ignored directories and outside `references/repos`:

- `.bin`
- `.ckpt`
- `.gguf`
- `.h5`
- `.onnx`
- `.pt`
- `.pth`
- `.safetensors`

Additional banned-by-policy items:

- model caches under the repository.
- full hidden-state tensor dumps.
- raw private data.
- checkpoint binaries.
- secrets and machine-local paths.
- large generated corpora.

`references/repos` is ignored and treated as scratch reference material. Do not rely on it as a production artifact store.
