# Review Checklist

Before sending jobs to the GPU machine:

- Triads validate with `afpt validate-triads`.
- Generated response schema is fixed before any bulk generation.
- No model weights or large binary artifacts are tracked.
- `selected_layers` and `selected_steps` are recorded in config.
- Study 1 plane fallback criteria are recorded with thresholds.
- Seeds and decoding parameters are fixed.
- Output manifests include file hashes.

Before human evaluation:

- Every response has `generation_status == ok`.
- Empty, irrelevant, or unsafe outputs are flagged.
- No participant-identifying prompt content is included.
- Same prompt multiple conditions are not assigned to the same rater.
- Condition labels are blinded.

Before analysis:

- Length is available as a covariate.
- Prompt, seed, rater, and participant A identifiers are present where needed.
- Planned contrasts are declared before inspecting final human ratings.
