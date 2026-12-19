# Experiment Protocol

## Dataset contract

Expression matrices are samples-by-features numeric tables. Feature IDs must
be unique and preserved. Labels must be aligned and have feasible stratified
fold counts.

## Fold-local requirements

Imputation, feature relevance, feature selection, scaling, classifier fitting,
and hyperparameter tuning must be fitted within the relevant training fold.
Outer test labels and samples must never enter selector fitting.

## Primary Golub protocol

- k = 50
- fixed lambda = 0.5
- inner-CV lambda grid: 0, 0.01, 0.05, 0.1, 0.25, 0.5, 1
- sqrt pathway weighting
- 5 outer folds
- 3 repeats
- 3 inner folds
- identical classifier C grid

Primary methods: M1, M2, M4-original, M4-normalized, M6a, M6b, M6c.

M3, M5, and propagated top-k remain diagnostic supplementary methods.

## Checkpoints

Checkpoint paths are dataset- and experiment-specific. Each checkpoint stores
a deterministic experiment fingerprint. Incompatible checkpoints are preserved
and a separate path is created.

## Commands

```bash
PYTHONPATH=src .venv/bin/python examples/ablation_feature_selectors.py \
  --cache-dir .phase3-cache \
  --checkpoint-dir .phase3-checkpoints \
  --results-dir .phase3-validation \
  --n-jobs -1
```

Use `caffeinate -i` on macOS for an overnight run.

## Reporting

Report balanced accuracy, macro-F1, feature Jaccard/Kuncheva/Nogueira,
pathway Jaccard/Nogueira, mean absolute correlation, C1/C2/C3, weighted
coverage, annotation degree statistics, concentration, unannotated proportion,
unique mapped genes, runtime, and paired outer-fold differences.
