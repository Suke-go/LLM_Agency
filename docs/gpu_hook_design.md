# GPU Hook Design Acceptance Notes

This note defines the acceptance contract for `scripts/gpu_generate.py` and
`src/afpt.interventions.register_forward_hooks`. It is intentionally a runner
design note, not a full implementation plan.

## Scope

Study 1 hidden-state extraction and Study 2/3 intervention generation are
separate paths.

Study 1 uses direct model calls with `model(..., output_hidden_states=True,
use_cache=False)` in `scripts/gpu_extract_hidden_states.py`. That path is for
observing prompt activations and writing hidden-state artifacts. It should not
install intervention hooks.

Study 2/3 uses `model.generate(...)` in `scripts/gpu_generate.py` with forward
hooks attached to selected transformer layers. That path is for generation
under AF-PT 2D tilt, 1D tilt, or CAA additive steering. It should not depend on
`output_hidden_states=True` for the intervention itself.

## Layer Routing

`InterventionSpec.layer` is a zero-based decoder-block index. The default
resolver accepts common Hugging Face layouts such as `model.model.layers` and
`model.transformer.h`. If a model family exposes a different block layout, the
GPU runner must pass an explicit `layer_resolver`.

The hook target is the block output hidden state. The accepted hidden-state
shape is any tensor whose last axis is `hidden_dim`; for generation this is
expected to be `(batch, sequence, hidden_dim)`. Pure helpers also accept a
single vector `(hidden_dim,)` for CPU tests.

## Step Masking

Generation step is a runner-level concept, not something provided directly by
Transformers hooks. The hook skeleton accepts a `step_provider` or reads
`activation_bank["_current_step"]`; a production runner must update that value
around `model.generate` calls or replace it with an equivalent state object.

`step_start` and `step_end` are a half-open interval:

```text
step_start <= step < step_end
```

`step_stride` keeps every Nth accepted step from `step_start`. `step=None`
represents prefill or unknown phase. Current pure-function semantics apply a
step-masked intervention only when the step is known; unmasked interventions
may apply during prefill.

## Token Indexing

`token_index` is applied on the sequence axis, which is the second-to-last
axis. For a full hidden tensor `(batch, sequence, hidden_dim)`, `token_index=-1`
means the last sequence position visible to that forward pass.

With cached generation, later decoder forwards usually contain only the newly
generated token with sequence length `1`. In that phase, `token_index=0` and
`token_index=-1` both target the current generated token. Absolute prompt
positions are not reliably addressable from the block output alone when cache
is enabled.

Acceptance rule: any implementation that needs absolute prompt-token edits
throughout generation must either run with `use_cache=False` or maintain an
explicit position/state mapping from `position_ids`. Implementations that keep
the default cache behavior should document `token_index` as relative to the
current forward-pass hidden tensor.

## Cache Use

`model.generate` commonly uses KV cache. This changes what hooks see:

- prefill forward sees the prompt sequence;
- decode forwards often see one token at a time;
- layer masks shaped like the original prompt sequence may not broadcast to
  decode-step hidden states;
- applying an intervention to cached keys/values retroactively is out of scope
  for the current hook skeleton.

For deterministic acceptance tests, the GPU runner should record whether
`use_cache` was enabled, the hidden tensor shape observed by each hook phase,
and the step/token policy used.

## Layer Masks

`layer_mask_key` points into the activation bank. A mask can match the full
hidden tensor shape or omit the final hidden dimension, e.g. `(batch, sequence)`
for `(batch, sequence, hidden_dim)`. The intended merge rule is equivalent to
`apply_layer_mask(original, edited, mask)`.

Masks are scoped to the layer that receives the hook. Cross-layer masks must be
stored under separate keys or carry enough metadata for the GPU runner to reject
shape-incompatible use.

## Intervention Math Contract

The torch hook implementation must preserve the CPU pure-function semantics:

- AF-PT 2D tilt rotates inside an orthonormal basis of shape `(2, hidden_dim)`
  and leaves the orthogonal residual unchanged;
- 1D tilt preserves L2 norm by rotating between the unit direction and the
  existing orthogonal residual;
- CAA add applies `hidden + coefficient * direction`, optionally normalizing
  the direction first;
- token selection merges edited values back only at `token_index`;
- layer masking merges edited values only where the mask is true.

Transformers and torch imports must remain lazy. Importing
`scripts/gpu_generate.py` on a CPU-only machine must not import Transformers or
download weights.
