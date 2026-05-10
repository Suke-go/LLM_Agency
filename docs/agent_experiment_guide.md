# Agent Experiment Guide

This guide defines how to use coding agents for AF-PT experiments without
turning them into search engines or uncontrolled GPU operators.

## Operating Principle

Agents should own bounded work packages. A good task has:

- a clear write set;
- a concrete artifact to produce;
- a validation command;
- a definition of done;
- no model-weight download unless explicitly assigned to the GPU machine.

Do not ask an agent to "research everything." Ask it to implement or review one
bounded part of the pipeline.

## Roles

### Study Director

Human-owned role. Decides whether a result is scientifically usable.

Responsibilities:

- approve model choice and revision;
- approve triad quality criteria;
- decide whether Study 1 supports AF-PT or fallback baselines;
- approve any human-subject workflow changes.

### Data Agent

Owns triad and prompt preparation.

Typical tasks:

- create `data/validated/triads_pilot.jsonl`;
- check length ratio and semantic equivalence flags;
- screen Study 3 prompts for PII and scenario fit;
- run `python -m afpt.cli validate-triads ...`;
- run `python -m afpt.cli validate-prompts ...`.

Definition of done:

- JSONL validates;
- scenario counts are reported;
- known exclusions are documented.

### Study 1 Diagnostics Agent

Owns hidden-state summary consumption, probe diagnostics, direction consistency,
and LID/ID purity diagnostics.

Typical tasks:

- validate `artifacts/hidden_states/hidden_state_summary.jsonl`;
- build `a_l`, `u_l`, and plane artifacts;
- report probe AUROC, balanced accuracy, LID/ID, and random/style baselines;
- recommend candidate layers or fallback to 1D.

Definition of done:

- diagnostics table is produced;
- layer selection rationale is documented;
- failure criteria are explicit.

### GPU Runner Agent

Runs on the GPU machine only.

Typical tasks:

- pin model revision;
- run hidden-state extraction;
- run generation smoke tests;
- return `GenerationRecord` JSONL and manifests;
- never commit model weights or caches.

Definition of done:

- returned JSONL validates locally;
- manifest is produced;
- GPU environment is recorded.

### Intervention Agent

Owns AF-PT/CAA/1D implementation behavior.

Typical tasks:

- verify hook writes activations at selected layers;
- test cache and token-index behavior;
- check norm preservation for AF-PT/1D;
- compare no-intervention and intervention outputs on smoke prompts.

Definition of done:

- smoke outputs change when expected;
- no prompt text leaks into `response_text`;
- intervention parameters are recorded in metadata.

### Analysis Agent

Owns scoring and analysis-ready tables.

Typical tasks:

- run proxy scoring;
- validate human rating tables;
- prepare length-aware tables;
- document which analyses are downstream, not raw scoring.

Definition of done:

- scored CSV is generated;
- row counts match input;
- no row filtering happened during scoring unless explicitly requested.

### QA Agent

Owns final checks before handoff or merge.

Typical tasks:

- run `pytest`;
- run `check_artifacts.py`;
- run preflight or strict gate at the correct time;
- inspect `git status --short --ignored`;
- check no forbidden files are tracked.

Definition of done:

- test output is recorded;
- known expected failures are named;
- risky files are ignored or removed from the package.

## Task Template

Use this shape when assigning an agent:

```text
Task:
Owner role:
Write set:
Inputs:
Outputs:
Validation command:
Definition of done:
Do not touch:
Known risks:
```

Example:

```text
Task: Build Study 1 pilot triads.
Owner role: Data Agent
Write set: data/validated/triads_pilot.jsonl, docs/data_preparation.md
Inputs: data/templates/triad_example.jsonl
Outputs: 100 triads with agent/user/neutral responses
Validation command: python -m afpt.cli validate-triads data/validated/triads_pilot.jsonl
Definition of done: validation passes; scenario counts reported; exclusions logged
Do not touch: src/afpt/interventions.py
Known risks: prompt wording may overfit to pronoun differences
```

## Experiment Decision Gates

### Gate A: Before GPU Handoff

```bash
python -m pytest -q
python scripts/check_artifacts.py
python scripts/check_artifacts.py --preflight
```

`--preflight` must pass before the GPU runner starts real jobs.

### Gate B: After Study 1 Pilot

Proceed to AF-PT only if:

- agent/user/neutral probe AUROC is at least 0.70 on candidate layers;
- direction consistency exceeds random baselines;
- `a_l` and `u_l` are not effectively parallel;
- contrast ID is below random-pair baseline or shows stable 1D structure;
- style contrast does not align strongly with agency axes.

Otherwise, report CAA/1D baselines and treat AF-PT as unsupported for that model
or layer range.

### Gate C: Before Study 3 Human Evaluation

```bash
python -m afpt.cli validate-generations artifacts/generations/study3_responses.jsonl
python -m afpt.cli assign-study3 artifacts/generations/study3_responses.jsonl \
  --raters 160 \
  --ratings-per-response 3 \
  --responses-per-rater 16 \
  -o artifacts/assignments/study3_assignments.jsonl
```

Then manually verify no PII or condition labels appear in participant-facing
materials.

## Agent Handoff Notes

When an agent finishes, require:

- changed files;
- commands run;
- pass/fail results;
- known unresolved risks;
- exact next task suggestion.

Do not accept "looks good" without file references and validation output.
