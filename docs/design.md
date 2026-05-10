# AF-PT Implementation Design

## Scope

This repository owns everything before GPU-side model execution and everything
after generated artifacts return. It defines schemas, configs, pure vector
operations, diagnostics, scoring, and analysis table preparation. The GPU
machine owns model download, hidden-state extraction, and generation.

## Study 1 Artifacts

Input triads are JSONL records with:

- `triad_id`
- `scenario`
- `prompt`
- `agent_response`
- `user_response`
- `neutral_response`
- optional `metadata`

The GPU runner should emit hidden-state summaries rather than full activation
caches:

- `triad_id`
- `condition`: `agent`, `user`, or `neutral`
- `layer`
- `pooling`
- `vector_path`
- `token_length`
- `model_name`

Study 1 then computes:

- `a_l = mean(h_agent - h_neutral)`
- `u_l = mean(h_user - h_neutral)`
- orthonormal agency plane rows `[e_a, e_u]`
- fallback to 1D when `u_l` is parallel to `a_l`
- LID/ID purity diagnostics on normalized contrast sets

## Study 2/3 Generated Response Schema

Each generated response is one JSONL row:

- `response_id`
- `prompt_id`
- `scenario`
- `condition`
- `intervention_type`
- `target`
- `model_name`
- `seed`
- `temperature`
- `top_p`
- `max_new_tokens`
- `response_text`
- `token_length`
- `generation_status`
- optional `layer_mask`, `step_mask`, `eta`, `theta_max_degrees`

This flat schema is the handoff contract between the GPU machine and the CPU
analysis pipeline.

## Intervention Geometry

CAA uses additive steering:

`h' = h + alpha * v`

1D tilt rotates `h` toward a single target direction while preserving norm.

AF-PT stores plane bases as row-major arrays with shape `(2, hidden_dim)`.
Coordinates are `z = basis @ h`. The out-of-plane component is unchanged. The
in-plane direction is rotated toward `[1, 0]` for proactive or `[0, 1]` for
delegative conditions, clipped by `theta_max` and scaled by `eta`.

## Non-Goals

- No model weights in Git.
- No hidden-state full tensor dumps in returned artifacts or Git. GPU-local
  scratch dumps are allowed only as temporary, non-returned debugging files.
- No LLM-as-judge dependency in the core CPU scoring path.
