# Roadmap

## Phase 0: Public Repo Readiness

- Confirm no private data or model weights are tracked.
- Keep `references/repos/` ignored.
- Publish the repo with docs, configs, templates, and CPU tests.

## Phase 1: Study 1 Pilot

- Create 100 validated triads.
- Run `validate-triads`.
- Extract hidden-state summaries on the GPU host for a narrow layer set.
- Run probe, direction consistency, and LID/ID diagnostics.
- Select candidate layers or record fallback to 1D tilt.

## Phase 2: Intervention Pilot

- Build plane artifacts from Study 1 summaries.
- Run no-intervention, prompt-only, CAA, 1D tilt, and AF-PT smoke generations.
- Verify `GenerationRecord` schema and proxy scoring.
- Decide whether step masking is stable enough for the main run.

## Phase 3: Study 2 Main

- Generate 2 main scenarios x 50 prompts plus transfer prompts.
- Run 3 seeds per condition.
- Produce scored tables and length-aware downstream analyses.

## Phase 4: Study 3

- Collect participant A prompts.
- Select 120 prompts after screening.
- Generate 7 conditions.
- Create blinded participant B assignment.
- Validate ratings and run mixed-effects analysis outside the lightweight
  scoring helpers.
