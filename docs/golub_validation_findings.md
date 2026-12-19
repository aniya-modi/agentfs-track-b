# Golub Validation Findings

## Status

This document records exploratory Golub findings only. It does not establish
clinical or external-cohort validity.

## Historical Phase 2 observations

- M4-original raw fixed lambda=0.5 had balanced accuracy 0.9526.
- M6b and M6c fixed lambda=0.5 had balanced accuracy 0.9726 in the recorded
  run.
- M4 C1/C2/C3 was 0.9195/0.5423/0.2776.
- M6c C1/C2/C3 was 0.7968/0.6379/0.5119.

These values are exploratory and must be compared with the corrected Phase 3
matched protocol before interpretation.

## Corrected methodology

Phase 3 adds:

- M4 normalized max_initial comparison
- true coverage-induced winner-change rate
- exact gene-level audit
- fingerprint-validated checkpoints
- machine-readable fold exports
- M6 randomized topology controls

## Limitations

Golub is a small single-dataset benchmark. KEGG coverage is an annotation
property, not biological validation. Randomized topology controls distinguish
genuine arrangement from structural degree effects but do not prove mechanism.
