"""Collect the requested metrics from saved matched research runs."""
import csv
import json
from pathlib import Path
import numpy as np
from run_research_baselines import load_cohort
from summarize_research_experiments import DATASETS, gene_incidence, PLATFORMS

out=Path("data/results/research_metrics")
out.mkdir(parents=True,exist_ok=True)
rows=[]
for dataset in DATASETS:
    _,_,ids,_,H,_=load_cohort(dataset)
    lookup={str(v):i for i,v in enumerate(ids)}
    degree=np.asarray(H.getnnz(axis=1)).ravel()
    for folder in ("coverage_designs","research_baselines"):
        report=json.loads((Path("data/results")/folder/(dataset+".json")).read_text())
        for method,r in report["methods"].items():
            folds=r["folds"]
            assert len(folds)==15
            degrees=[float(degree[[lookup[str(v)] for v in f["selected_probe_ids"]]].mean()) for f in folds]
            rows.append({"dataset":dataset,"method":method,"folds":len(folds),
                "balanced_accuracy":r["mean_balanced_accuracy"],"macro_f1":r["mean_macro_f1"],
                **{f"probe_c{k}":float(np.mean([f[f"c{k}"] for f in folds])) for k in (1,2,3)},
                "jaccard_stability":r["jaccard_stability"],"kuncheva_stability":r["kuncheva_stability"],
                "nogueira_stability":r["nogueira_stability"],"mean_annotation_degree":float(np.mean(degrees)),
                "mean_absolute_correlation":r["mean_absolute_correlation"],
                "mean_fold_runtime_seconds":r["mean_runtime_seconds"],
                "sum_fold_runtime_seconds":float(sum(r["fold_runtime_seconds"]))})
with (out/"metrics.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(out/"README.md").write_text("""# Research metrics

Each row summarizes 15 matched outer folds (5 folds × 3 repeats), using 50 selected probes. Balanced accuracy and macro-F1 are fold means. C1/C2/C3 are fractions of reachable pathways with at least 1/2/3 selected probe memberships. Multiple probes can map to one gene. Distinct-gene coverage is separately available in step5_summary/metrics.csv.

Feature stability is reported using Jaccard, Kuncheva and Nogueira across outer-fold panels. Mean annotation degree counts pathways per selected probe on the original incidence matrix. Redundancy is mean absolute pairwise Pearson correlation on training-fold expression values.

Runtime is measured per outer fold including inner tuning and refit. Some runs used a fold-local support cache and concurrent jobs, so these wall-clock measurements are descriptive and should not be used as a controlled speed comparison. Overlapping folds make stability and performance summaries dependent.
""")
print("Collected",len(rows),"rows")
