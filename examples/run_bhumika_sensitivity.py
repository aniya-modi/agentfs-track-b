"""Sweep hypergraph relevance-propagation weight and feature count."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.extend([str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "examples")])

from agentfs.baseline_selectors import FoldLocalVarianceScreen
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.statistics import bootstrap_mean_ci
from agentfs.hypergraph_centrality import HypergraphPropagationSelector
from run_bhumika_baseline_suite import build_entrez_incidence, load_dataset
from run_month4_benchmark import build_kegg_incidence, KEGG_SNAPSHOT_PATH


def main():
    weights = (0.0, 0.2, 0.4, 0.6, 0.8)
    feature_counts = (20, 50, 100)
    datasets = ("golub", "cumida_GSE10797", "cumida_GSE45827")
    report = {
        "status": "completed_three_dataset_sensitivity",
        "design": {
            "cv": "5-fold stratified CV repeated 3 times; same 15 splits for all settings",
            "random_state": 42,
            "propagation_weight_parameter": "HypergraphPropagationSelector.propagation_weight",
            "weights": list(weights),
            "selected_features": list(feature_counts),
            "classifier": "median imputation, selector, standard scaling, balanced logistic regression C=1",
            "fold_local_variance_screen": "top 1000 by training-fold variance when input p > 1000",
            "bootstrap_ci": "percentile bootstrap over repeated outer splits; descriptive due overlap",
            "dataset_ids": "GPL80 probes for Golub; Entrez gene IDs in the two CuMiDa matrices",
            "feature_universe_note": "Golub uses all 7,129 original Hu6800 probes; CuMiDa uses training-fold-only top-variance screening to 1,000 candidates.",
        },
        "kegg_snapshot": {
            "path": str(KEGG_SNAPSHOT_PATH.relative_to(PROJECT_ROOT)),
            "retrieved_at_utc": json.loads(KEGG_SNAPSHOT_PATH.read_text(encoding="utf-8"))["retrieved_at_utc"],
        },
        "datasets": {},
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, dataset in zip(axes, datasets):
        X, y, feature_ids, metadata = load_dataset(dataset)
        H = build_kegg_incidence(feature_ids) if dataset == "golub" else build_entrez_incidence(feature_ids)
        coverage = float(np.count_nonzero(np.asarray(H.sum(axis=1)).ravel()) / H.shape[0])
        print(f"{dataset}: {X.shape}, pathway coverage={coverage:.3f}", flush=True)
        configurations = []
        for k in feature_counts:
            for weight in weights:
                base_factory = lambda k=k, weight=weight: HypergraphPropagationSelector(
                    H=H, top_k=k, propagation_weight=weight
                )
                factory = (
                    (lambda base_factory=base_factory: FoldLocalVarianceScreen(base_factory(), 1000))
                    if X.shape[1] > 1000 else base_factory
                )
                print(f"  k={k}, w={weight:.1f}", flush=True)
                result = run_repeated_nested_cv(
                    X, y, factory, {"classifier__C": [1.0]},
                    n_splits=5, n_repeats=3, inner_splits=3,
                    random_state=42, feature_ids=feature_ids,
                    H=H,
                    sample_ids=metadata["sample_ids"],
                    n_jobs=1,
                )
                configurations.append({
                    "k": k,
                    "propagation_weight": weight,
                    "mean_accuracy": result["mean_accuracy"],
                    "accuracy_bootstrap_ci": bootstrap_mean_ci(result["fold_accuracy"]),
                    "mean_balanced_accuracy": result["mean_balanced_accuracy"],
                    "balanced_accuracy_bootstrap_ci": bootstrap_mean_ci(result["fold_balanced_accuracy"]),
                    "mean_macro_f1": result["mean_macro_f1"],
                    "macro_f1_bootstrap_ci": bootstrap_mean_ci(result["fold_macro_f1"]),
                    "feature_reduction_ratio": float(1 - k / X.shape[1]),
                    "kuncheva_stability": result["kuncheva_stability"],
                    "nogueira_stability": result["nogueira_stability"],
                    "mean_selected_feature_redundancy": result["mean_absolute_correlation"],
                    "mean_selected_pathway_coverage": result["mean_pathway_coverage"],
                    "mean_split_wall_clock_seconds": float(np.mean(
                        [fold["runtime_seconds"] for fold in result["fold_records"]]
                    )),
                    "total_wall_clock_seconds": float(np.sum(result["fold_runtime_seconds"])),
                    "fold_metrics": result["fold_records"],
                })
        report["datasets"][dataset] = {
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "class_counts": {str(label): int(count) for label, count in zip(*np.unique(y, return_counts=True))},
            "metadata": metadata,
            "pathway_coverage": coverage,
            "incidence_shape": list(H.shape),
            "incidence_memberships": int(H.nnz),
            "configurations": configurations,
        }
        for k in feature_counts:
            group = [row for row in configurations if row["k"] == k]
            ax.plot([row["propagation_weight"] for row in group],
                    [row["mean_balanced_accuracy"] for row in group],
                    marker="o", label=f"k={k}")
        ax.set_title(dataset.replace("cumida_", ""))
        ax.set_xlabel("Relevance propagation blend weight")
        ax.set_xticks(weights)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean balanced accuracy")
    axes[-1].legend(title="Selected features", loc="best")
    figure.suptitle("Hypergraph relevance propagation sensitivity")
    figure.tight_layout()
    plot_path = PROJECT_ROOT / "data/results/bhumika_sensitivity_3datasets.png"
    figure.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    report["plot"] = str(plot_path.relative_to(PROJECT_ROOT))
    output = PROJECT_ROOT / "data/results/bhumika_sensitivity_3datasets.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
