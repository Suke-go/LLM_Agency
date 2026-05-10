# Study 1 Diagnostics

This document covers the CPU-side diagnostics that run after the GPU machine
has emitted hidden-state artifacts. No model weights or GPU tensors are needed
in this repository.

## Inputs

Probe helpers expect a feature matrix `X` with shape `(n_samples, hidden_dim)`
and a one-dimensional label vector `y`. These can be built from pooled
hidden-state summaries, contrast vectors, or plane coordinates.

Recommended labels for initial checks:

- `agent` versus `neutral`
- `user` versus `neutral`
- `agent` versus `user`
- high versus low projection on a Study 1 agency-plane axis

## Probe API

`src.afpt.probes` provides:

- `train_test_split`: reproducible CPU split, stratified by default
- `balanced_accuracy`: macro recall across labels
- `auroc`: binary AUROC with average-rank tie handling
- `evaluate_predictions`: compact metric summary for externally trained probes
- `fit_linear_probe`: optional sklearn-backed LDA or logistic probe
- `permutation_test`: label-permutation null model skeleton

The metric helpers require NumPy. `fit_linear_probe` additionally requires
scikit-learn and raises a clear `ImportError` if it is unavailable. Tests use
`pytest.importorskip` so optional dependency gaps are explicit rather than
silent.

## Suggested Workflow

1. Load hidden-state artifact rows for one model, layer, and pooling strategy.
2. Build `X` from vectors and `y` from conditions or derived plane labels.
3. Run `train_test_split` and train either a local classifier or
   `fit_linear_probe(kind="lda")`.
4. Report held-out balanced accuracy for all label sets. Report AUROC only for
   binary labels with continuous decision scores.
5. Use `permutation_test` with the same statistic to compare against a
   label-shuffled baseline.

Permutation tests should keep the feature matrix fixed and shuffle labels. For
small datasets, increase permutations only after the deterministic pipeline is
working, because the same statistic function may retrain the probe each trial.
