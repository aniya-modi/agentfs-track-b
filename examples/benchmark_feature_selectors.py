"""Benchmark feature-selection methods with repeated nested CV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import SelectKBest, f_classif

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.coverage_greedy import CoverageGreedySelector
from agentfs.evaluation import kuncheva_stability_index, run_repeated_nested_cv
from agentfs.hypergraph_experiments import BioStatSoftRedundancySelector
from agentfs.kegg import build_kegg_incidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLUB_PATH = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLUB_PATH = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
ANNOTATION_PATH = PROJECT_ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv"
COVERAGE_LAMBDA_VALUES = [0.0, 0.1, 0.5]


def _make_experiments(H: sparse.csr_matrix) -> list[tuple[str, object, dict[str, list[object]]]]:
    """Describe estimators and their inner-CV search spaces."""
    return [
        (
            "Univariate F-score baseline",
            lambda: SelectKBest(score_func=f_classif, k=50),
            {"selector__k": [50, 100], "classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "MI-prefiltered mRMR-MID",
            lambda: MRMRSelector(top_k=50, candidate_pool=500),
            {"selector__top_k": [50, 100], "classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "L1 logistic selector",
            lambda: LassoSelector(top_k=50, C=1.0),
            {
                "selector__top_k": [50, 100],
                "selector__C": [0.5, 1.0],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        (
            "Biological/statistical soft redundancy",
            lambda: BioStatSoftRedundancySelector(H=H, top_k=50, alpha=0.5, gamma=0.25),
            {
                "selector__top_k": [50, 100],
                "selector__alpha": [0.25, 0.5, 0.75],
                "selector__gamma": [0.0, 0.25],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        (
            "Pathway coverage greedy",
            lambda: CoverageGreedySelector(
                H=H,
                top_k=50,
                lambda_c=0.5,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            {
                "selector__top_k": [50],
                "selector__lambda_c": COVERAGE_LAMBDA_VALUES,
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
    ]


def _fixed_k_grid(param_grid: dict[str, list[object]]) -> dict[str, list[object]]:
    return {
        key: values
        for key, values in param_grid.items()
        if not key.endswith("__k") and not key.endswith("__top_k")
    }


def _coverage_metrics(
    H: sparse.csr_matrix,
    selected_indices: list[np.ndarray],
) -> tuple[float, float]:
    """Return mean covered-pathway count and mean sqrt-weighted coverage."""
    pathway_sizes = np.asarray(H.sum(axis=0)).ravel()
    weights = np.zeros(pathway_sizes.shape[0], dtype=float)
    valid = pathway_sizes > 0
    weights[valid] = 1.0 / np.sqrt(pathway_sizes[valid])

    covered_counts: list[int] = []
    weighted_coverages: list[float] = []
    for indices in selected_indices:
        covered = np.asarray(H[np.asarray(indices, dtype=int)].sum(axis=0)).ravel() > 0
        covered_counts.append(int(covered.sum()))
        weighted_coverages.append(float(weights[covered].sum()))
    return float(np.mean(covered_counts)), float(np.mean(weighted_coverages))


def main() -> None:
    frame = pd.read_csv(GOLUB_PATH, compression="gzip")
    labels = (frame["target"].astype(str) == "AML").astype(int).to_numpy()
    expression = frame.drop(columns=["target"])
    probe_ids = list(expression.columns)
    X = expression.to_numpy(dtype=float)

    print(f"Loaded Golub reference: {X.shape[0]} samples × {X.shape[1]} probes")
    print("Building probe-by-KEGG-pathway incidence matrix...")
    H, kegg_hashes = build_kegg_incidence(probe_ids)
    print(f"H: {H.shape[0]} probes × {H.shape[1]} pathways; {H.nnz} memberships")
    for filename, digest in kegg_hashes.items():
        print(f"KEGG snapshot SHA-256 ({filename}): {digest}")

    summary: list[dict[str, str]] = []
    coverage_summary: list[dict[str, str]] = []
    for name, selector_factory, grid in _make_experiments(H):
        print(f"Running repeated nested CV for {name}...")
        result = run_repeated_nested_cv(
            X,
            labels,
            selector_factory=selector_factory,
            param_grid=grid,
            n_splits=5,
            n_repeats=3,
            inner_splits=3,
        )
        fixed_k_result = run_repeated_nested_cv(
            X,
            labels,
            selector_factory=selector_factory,
            param_grid=_fixed_k_grid(grid),
            n_splits=5,
            n_repeats=3,
            inner_splits=3,
        )
        kuncheva = kuncheva_stability_index(
            fixed_k_result["selected_indices"], n_total_features=X.shape[1]
        )
        row = {
            "Method": name,
            "Accuracy": f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}",
            "Balanced accuracy": (
                f"{result['mean_balanced_accuracy']:.4f} ± {result['std_balanced_accuracy']:.4f}"
            ),
            "Macro F1": f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}",
            "Jaccard (tuned)": f"{result['jaccard_stability']:.4f}",
            "Kuncheva (fixed k)": f"{kuncheva:.4f}",
        }
        summary.append(row)
        if name == "Pathway coverage greedy":
            mean_covered, mean_weighted = _coverage_metrics(H, result["selected_indices"])
            coverage_summary.append(
                {
                    "Mode": "Inner-CV tuned",
                    "Accuracy": row["Accuracy"],
                    "Balanced accuracy": row["Balanced accuracy"],
                    "Mean covered pathways": f"{mean_covered:.2f}",
                    "Mean sqrt-weighted coverage": f"{mean_weighted:.4f}",
                }
            )

    for lambda_c in COVERAGE_LAMBDA_VALUES:
        print(f"Running fixed lambda_c={lambda_c} coverage-greedy nested CV...")
        result = run_repeated_nested_cv(
            X,
            labels,
            selector_factory=lambda lambda_c=lambda_c: CoverageGreedySelector(
                H=H,
                top_k=50,
                lambda_c=lambda_c,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            param_grid={
                "selector__top_k": [50],
                "selector__lambda_c": [lambda_c],
                "classifier__C": [0.1, 1.0, 10.0],
            },
            n_splits=5,
            n_repeats=3,
            inner_splits=3,
        )
        mean_covered, mean_weighted = _coverage_metrics(H, result["selected_indices"])
        coverage_summary.append(
            {
                "Mode": f"lambda_c={lambda_c}",
                "Accuracy": (f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}"),
                "Balanced accuracy": (
                    f"{result['mean_balanced_accuracy']:.4f} ± "
                    f"{result['std_balanced_accuracy']:.4f}"
                ),
                "Mean covered pathways": f"{mean_covered:.2f}",
                "Mean sqrt-weighted coverage": f"{mean_weighted:.4f}",
            }
        )

    print("\n========== MONTH 2 REPEATED NESTED-CV SUMMARY ==========")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\n========== COVERAGE-GREEDY ACCURACY-COVERAGE SUMMARY ==========")
    print(pd.DataFrame(coverage_summary).to_string(index=False))


if __name__ == "__main__":
    main()
