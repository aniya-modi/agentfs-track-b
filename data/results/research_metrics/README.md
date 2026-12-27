# Research metrics

Each row summarizes 15 matched outer folds (5 folds × 3 repeats), using 50 selected probes. Balanced accuracy and macro-F1 are fold means. C1/C2/C3 are fractions of reachable pathways with at least 1/2/3 selected probe memberships. Multiple probes can map to one gene. Distinct-gene coverage is separately available in step5_summary/metrics.csv.

Feature stability is reported using Jaccard, Kuncheva and Nogueira across outer-fold panels. Mean annotation degree counts pathways per selected probe on the original incidence matrix. Redundancy is mean absolute pairwise Pearson correlation on training-fold expression values.

Runtime is measured per outer fold including inner tuning and refit. Some runs used a fold-local support cache and concurrent jobs, so these wall-clock measurements are descriptive and should not be used as a controlled speed comparison. Overlapping folds make stability and performance summaries dependent.
