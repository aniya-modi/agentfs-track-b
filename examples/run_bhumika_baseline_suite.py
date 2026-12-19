"""Run Bhumika's fixed-selector comparisons on the processed datasets present."""

from __future__ import annotations

import json
import sys
import csv
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from agentfs.baseline_selectors import (
    ElasticNetSelector,
    FoldLocalVarianceScreen,
    LassoSelector,
    MRMRSelector,
    PairwiseGraphSelector,
    PathwayGroupLassoSelector,
    RandomForestImportanceSelector,
    ReliefFSelector,
    SVMRFESelector,
)
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.hypergraph_centrality import HypergraphPropagationSelector
from agentfs.statistics import (
    corrected_resampled_t_test, critical_difference_plot,
    friedman_with_posthoc, holm_adjust,
)
from run_month4_benchmark import build_kegg_incidence, KEGG_SNAPSHOT_PATH
from scipy import sparse


def load_dataset(name: str):
    if name.startswith("cumida_"):
        accession = name.removeprefix("cumida_")
        path = PROJECT_ROOT / "data/reference" / f"{accession}_CuMiDa.csv"
        frame = pd.read_csv(path)
        sample_ids = frame.iloc[:, 0].astype(str)
        frame = frame.drop(columns=[frame.columns[0]])
        target = frame.pop("Class").astype(str)
        X_frame = frame
        if accession == "GSE45827":
            # Repeated GSM accessions represent repeated arrays; aggregate them
            # before CV so arrays from one GEO sample cannot cross folds.
            gsm = sample_ids.str.extract(r"(GSM\d+)", expand=False)
            if gsm.isna().any():
                raise ValueError("CuMiDa sample names must contain GEO GSM identifiers")
            joined = X_frame.copy()
            joined["__class"] = target.to_numpy()
            joined["__gsm"] = gsm.to_numpy()
            if (joined.groupby("__gsm")["__class"].nunique() > 1).any():
                raise ValueError("Duplicate GSM rows have conflicting class labels")
            X_frame = joined.groupby("__gsm", sort=False).mean(numeric_only=True)
            target = joined.groupby("__gsm", sort=False)["__class"].first()
        X = X_frame.to_numpy(dtype=float)
        return X, target.to_numpy(), [str(col) for col in X_frame.columns], {
            "source": "CuMiDa processed microarray data via Zenodo 10.5281/zenodo.4846212",
            "accession": accession,
            "platform": "GPL571" if accession == "GSE10797" else "GPL570",
            "feature_ids": "Entrez gene identifiers carried in gene_<Entrez ID> columns",
            "pre_cv_rows": int(len(sample_ids)),
            "duplicates_aggregated_by_gsm": accession == "GSE45827",
        }
    frame = pd.read_csv(PROJECT_ROOT / "data/processed" / f"{name}_processed.csv")
    target = frame.pop("target")
    if name == "golub":
        y = (target.astype(str) == "AML").astype(int).to_numpy()
    else:
        y = target.to_numpy()
    return frame.to_numpy(dtype=float), y, [str(col) for col in frame.columns], {
        "source": "project processed dataset",
        "platform": "GPL80" if name == "golub" else "unknown",
        "feature_ids": "GPL80 probes" if name == "golub" else "unverified att_* positions",
    }


def build_entrez_incidence(feature_ids: list[str]):
    snapshot = json.loads(KEGG_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    gene_pathways: dict[str, set[str]] = {}
    all_pathways: set[str] = set()
    for line in snapshot["link_pathway_hsa"].splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            gene = parts[0].removeprefix("hsa:")
            pathway = parts[1].removeprefix("path:")
            gene_pathways.setdefault(gene, set()).add(pathway)
            all_pathways.add(pathway)
    pathway_idx = {pathway: i for i, pathway in enumerate(sorted(all_pathways))}
    rows, cols = [], []
    for row, feature_id in enumerate(feature_ids):
        gene_id = str(feature_id).removeprefix("gene_")
        for pathway in gene_pathways.get(gene_id, ()):
            rows.append(row)
            cols.append(pathway_idx[pathway])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                             shape=(len(feature_ids), len(pathway_idx)))


def method_factories(dataset: str, H=None):
    methods = {
        "ReliefF": lambda: ReliefFSelector(top_k=50, n_neighbors=10),
        "SVM-RFE": lambda: SVMRFESelector(top_k=50, C=1.0, step=0.2),
        "Elastic net": lambda: ElasticNetSelector(top_k=50, C=1.0, l1_ratio=0.5),
        "Random forest importance": lambda: RandomForestImportanceSelector(
            top_k=50, n_estimators=100, random_state=42
        ),
        "MI-prefiltered mRMR-MID": lambda: MRMRSelector(top_k=50, candidate_pool=100, n_bins=5),
        "L1 logistic": lambda: LassoSelector(top_k=50, C=1.0),
    }
    if H is not None:
        methods["Hypergraph propagation"] = lambda: HypergraphPropagationSelector(H=H, top_k=50)
        methods["Pairwise graph"] = lambda: PairwiseGraphSelector(H=H, top_k=50)
        methods["Pathway group lasso"] = lambda: PathwayGroupLassoSelector(
            H=H, top_k=50, group_penalty=0.05, max_iter=500, tolerance=1e-4
        )
    return methods


def main():
    report = {
        "status": "exploratory_available_processed_datasets",
        "design": {
            "cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42",
            "splits": 15,
            "classifier": "median imputation, selector, standard scaling, balanced logistic regression C=1",
            "selected_features": 50,
            "reduction_ratio": "1 - 50 / p",
            "runtime": "Per outer split includes preprocessing, selector, classifier fit and prediction",
            "bootstrap_ci": "percentile bootstrap over outer-split scores; descriptive because repeated folds overlap",
            "corrected_t": "Nadeau-Bengio corrected resampled t on balanced accuracy; test/train ratio 0.25 for 5-fold CV",
            "primary_comparison_metric": "balanced accuracy",
        },
        "datasets": {},
        "paired_tests": {},
    }
    dataset_names = ("golub", "colon", "cumida_GSE10797", "cumida_GSE45827")
    for dataset in dataset_names:
        X, y, feature_ids, dataset_info = load_dataset(dataset)
        H = None
        if dataset == "golub":
            print("Building/reusing the fixed KEGG mapping snapshot...", flush=True)
            H = build_kegg_incidence(feature_ids)
        elif dataset.startswith("cumida_"):
            H = build_entrez_incidence(feature_ids)
        if H is not None:
            report["kegg_snapshot"] = {
                "path": str(KEGG_SNAPSHOT_PATH.relative_to(PROJECT_ROOT)),
                "retrieved_at_utc": json.loads(KEGG_SNAPSHOT_PATH.read_text(encoding="utf-8"))["retrieved_at_utc"],
                "incidence_shape": list(H.shape),
                "memberships": int(H.nnz),
            }
        base_methods = method_factories(dataset, H)
        methods = {
            method: (
                (lambda factory=factory: FoldLocalVarianceScreen(factory(), max_features=1000))
                if X.shape[1] > 1000 else factory
            )
            for method, factory in base_methods.items()
        }
        results = {}
        for method, factory in methods.items():
            print(f"{dataset}: running {method} ({X.shape[0]} x {X.shape[1]})", flush=True)
            results[method] = run_repeated_nested_cv(
                X, y, factory,
                param_grid={"classifier__C": [1.0]},
                n_splits=5, n_repeats=3, inner_splits=3, random_state=42,
                feature_ids=feature_ids,
                H=H,
            )
            result = results[method]
            print(
                f"  Accuracy={result['mean_accuracy']:.4f}; Macro-F1={result['mean_macro_f1']:.4f}; "
                f"KSI={result['kuncheva_stability']:.4f}; Nogueira={result['nogueira_stability']:.4f}; "
                f"runtime={result['total_elapsed_seconds']:.1f}s", flush=True,
            )

        summary = {}
        for method, result in results.items():
            summary[method] = {
                key: result[key]
                for key in (
                    "mean_accuracy", "std_accuracy", "accuracy_bootstrap_ci",
                    "mean_balanced_accuracy", "mean_macro_f1", "std_macro_f1",
                    "balanced_accuracy_bootstrap_ci", "macro_f1_bootstrap_ci", "feature_reduction_ratio",
                    "jaccard_stability", "kuncheva_stability", "nogueira_stability",
                    "mean_selected_feature_redundancy", "mean_selected_pathway_coverage",
                    "kuncheva_comparable_pairs", "total_elapsed_seconds", "fold_metrics",
                )
                if key in result
            }
            summary[method]["fold_metrics"] = [
                {
                    "fold": index + 1,
                    "repeat": record["repeat_id"] + 1,
                    "fold_in_repeat": record["fold_id"] + 1,
                    "accuracy": record["outer_accuracy"],
                    "balanced_accuracy": record["outer_balanced_accuracy"],
                    "macro_f1": record["outer_macro_f1"],
                    "elapsed_seconds": record["runtime_seconds"],
                    "selected_feature_redundancy": record["mean_absolute_correlation"],
                    "selected_pathway_coverage": record.get("pathway_coverage"),
                    "best_params": {
                        "classifier__C": record["selected_classifier_c"]
                    },
                    "selected_indices": record["selected_feature_indices"],
                    "selected_feature_ids": record["selected_probe_ids"],
                }
                for index, record in enumerate(result["fold_records"])
            ]
            # Fixed top-k means the reduction ratio is identical across splits.
            summary[method]["feature_reduction_ratio"] = float(1 - 50 / X.shape[1])
        report["datasets"][dataset] = {
            "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "class_counts": {str(label): int(count) for label, count in zip(*np.unique(y, return_counts=True))},
            "feature_set_sha256": sha256("\n".join(feature_ids).encode()).hexdigest(),
            "input_sha256": sha256((
                (PROJECT_ROOT / "data/reference" / f"{dataset.removeprefix('cumida_')}_CuMiDa.csv")
                if dataset.startswith("cumida_") else
                (PROJECT_ROOT / "data/processed" / f"{dataset}_processed.csv")
            ).read_bytes()).hexdigest(),
            "dataset_info": dataset_info,
            "methods": summary,
        }

        names = list(results)
        comparisons = []
        raw_p = []
        for i, method_a in enumerate(names):
            for method_b in names[i + 1:]:
                scores_a = [fold["outer_balanced_accuracy"] for fold in results[method_a]["fold_records"]]
                scores_b = [fold["outer_balanced_accuracy"] for fold in results[method_b]["fold_records"]]
                comparison = corrected_resampled_t_test(
                    scores_a, scores_b, test_train_ratio=0.25
                )
                comparisons.append({"method_a": method_a, "method_b": method_b, **comparison})
                raw_p.append(comparison["p_value"])
        adjusted = holm_adjust(raw_p)
        for comparison, p_adj in zip(comparisons, adjusted):
            comparison["p_adjusted_holm"] = p_adj
        report["paired_tests"][dataset] = comparisons

    # Compare only methods available in every dataset; pairwise pathway methods
    # are omitted where there is no platform-matched pathway incidence matrix.
    common_methods = set.intersection(*(set(value["methods"]) for value in report["datasets"].values()))
    if len(report["datasets"]) >= 2 and len(common_methods) >= 3:
        dataset_means = {
            dataset: {method: values["methods"][method]["mean_balanced_accuracy"] for method in common_methods}
            for dataset, values in report["datasets"].items()
        }
        report["cross_dataset_friedman"] = friedman_with_posthoc(dataset_means)
        plot_path = PROJECT_ROOT / "data/results/bhumika_baseline_critical_difference.png"
        critical_difference_plot(dataset_means, str(plot_path), title="Baseline ranking by balanced accuracy")
        report["critical_difference_plot"] = str(plot_path.relative_to(PROJECT_ROOT))

    output = PROJECT_ROOT / "data/results/bhumika_baseline_suite.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []
    for dataset, dataset_result in report["datasets"].items():
        for method, result in dataset_result["methods"].items():
            rows.append({
                "dataset": dataset,
                "samples": dataset_result["n_samples"],
                "features": dataset_result["n_features"],
                "classes": dataset_result["n_classes"],
                "method": method,
                "accuracy_mean": result["mean_accuracy"],
                "balanced_accuracy_mean": result["mean_balanced_accuracy"],
                "balanced_accuracy_ci_low": result["balanced_accuracy_bootstrap_ci"][0],
                "balanced_accuracy_ci_high": result["balanced_accuracy_bootstrap_ci"][1],
                "macro_f1_mean": result["mean_macro_f1"],
                "macro_f1_ci_low": result["macro_f1_bootstrap_ci"][0],
                "macro_f1_ci_high": result["macro_f1_bootstrap_ci"][1],
                "feature_reduction_ratio": result["feature_reduction_ratio"],
                "mean_feature_redundancy": result["mean_selected_feature_redundancy"],
                "mean_selected_pathway_coverage": result["mean_selected_pathway_coverage"],
                "jaccard_stability": result["jaccard_stability"],
                "kuncheva_stability": result["kuncheva_stability"],
                "nogueira_stability": result["nogueira_stability"],
                "runtime_seconds": result["total_elapsed_seconds"],
            })
    csv_path = PROJECT_ROOT / "data/results/summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["summary_csv"] = str(csv_path.relative_to(PROJECT_ROOT))
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {output} and {csv_path}", flush=True)


def run_candidate_pool_sensitivity():
    """Evaluate mRMR MI-prefilter sizes on the shared repeated-CV splits."""
    from agentfs.statistics import corrected_resampled_t_test, holm_adjust

    output = PROJECT_ROOT / "data/results/bhumika_baseline_suite.json"
    report = json.loads(output.read_text(encoding="utf-8"))
    pool_sizes = (50, 100, 250, 500)
    sensitivity: dict[str, object] = {
        "protocol": {
            "outer_cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42",
            "classifier": "median imputation, selector, standard scaling, balanced LogisticRegression C=1",
            "selected_features": 50,
            "pool_sizes": list(pool_sizes),
            "feature_universe": "Golub: all 7,129 probes with no variance screen; Colon: processed 1,000 features; CuMiDa: training-fold-only top-variance screen to 1,000 candidates",
            "interpretation": "Exploratory candidate-pool sensitivity; pool 50 reduces mRMR to MI-prefilter ranking because k=50.",
        },
        "datasets": {},
    }

    for dataset in ("golub", "colon", "cumida_GSE10797", "cumida_GSE45827"):
        if dataset == "golub":
            frame = pd.read_csv(
                PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz",
                compression="gzip",
            )
            target = frame.pop("target").astype(str)
            y = target.map({"ALL": 0, "AML": 1}).to_numpy(dtype=int)
            X = frame.to_numpy(dtype=float)
            feature_ids = [str(column) for column in frame.columns]
            if X.shape != (72, 7129):
                raise ValueError(f"Expected original Golub 72 x 7,129 matrix; got {X.shape}")
        else:
            X, y, feature_ids, _ = load_dataset(dataset)
        H = None
        if dataset == "golub":
            H = build_kegg_incidence(feature_ids)
        elif dataset.startswith("cumida_"):
            H = build_entrez_incidence(feature_ids)

        results: dict[int, dict] = {}
        for pool_size in pool_sizes:
            base_factory = lambda pool_size=pool_size: MRMRSelector(
                top_k=50, candidate_pool=pool_size, n_bins=5
            )
            factory = (
                (lambda base_factory=base_factory: FoldLocalVarianceScreen(base_factory(), 1000))
                if dataset.startswith("cumida_") and X.shape[1] > 1000 else base_factory
            )
            print(f"{dataset}: mRMR MI candidate pool={pool_size}", flush=True)
            results[pool_size] = run_repeated_nested_cv(
                X,
                y,
                factory,
                param_grid={"classifier__C": [1.0]},
                n_splits=5,
                n_repeats=3,
                inner_splits=3,
                random_state=42,
                n_jobs=1,
                show_progress=False,
                feature_ids=feature_ids,
                H=H,
            )
            print(f"  completed pool={pool_size}", flush=True)

        reference_scores = results[100]["fold_balanced_accuracy"]
        tests = []
        raw_p = []
        for pool_size in (50, 250, 500):
            test = corrected_resampled_t_test(
                results[pool_size]["fold_balanced_accuracy"],
                reference_scores,
                test_train_ratio=0.25,
            )
            tests.append({"pool_size_vs_100": pool_size, **test})
            raw_p.append(test["p_value"])
        for test, adjusted in zip(tests, holm_adjust(raw_p)):
            test["p_adjusted_holm"] = adjusted

        elastic_factory = lambda: ElasticNetSelector(top_k=50, C=1.0, l1_ratio=0.5)
        if dataset.startswith("cumida_") and X.shape[1] > 1000:
            elastic_factory = lambda: FoldLocalVarianceScreen(
                ElasticNetSelector(top_k=50, C=1.0, l1_ratio=0.5), 1000
            )
        elastic_result = run_repeated_nested_cv(
            X,
            y,
            elastic_factory,
            param_grid={"classifier__C": [1.0]},
            n_splits=5,
            n_repeats=3,
            inner_splits=3,
            random_state=42,
            n_jobs=1,
            show_progress=False,
            feature_ids=feature_ids,
                H=H,
        )

        sensitivity["datasets"][dataset] = {
            "n_samples": int(len(y)),
            "n_input_features": int(X.shape[1]),
            "class_counts": {
                str(label): int(count)
                for label, count in zip(*np.unique(y, return_counts=True))
            },
            "pool_results": {
                str(pool_size): {
                    "mean_balanced_accuracy": result["mean_balanced_accuracy"],
                    "std_balanced_accuracy": result["std_balanced_accuracy"],
                    "mean_macro_f1": result["mean_macro_f1"],
                    "std_macro_f1": result["std_macro_f1"],
                    "jaccard_stability": result["jaccard_stability"],
                    "kuncheva_stability": result["kuncheva_stability"],
                    "nogueira_stability": result["nogueira_stability"],
                    "mean_runtime_seconds_per_fold": result["mean_runtime_seconds"],
                    "fold_records": [
                        {
                            "repeat_id": record["repeat_id"],
                            "fold_id": record["fold_id"],
                            "balanced_accuracy": record["outer_balanced_accuracy"],
                            "macro_f1": record["outer_macro_f1"],
                            "selected_feature_ids": record["selected_probe_ids"],
                        }
                        for record in result["fold_records"]
                    ],
                }
                for pool_size, result in results.items()
            },
            "paired_tests_vs_pool_100": tests,
            "elastic_net_convergence_diagnostics": [
                {
                    "repeat_id": record["repeat_id"],
                    "fold_id": record["fold_id"],
                    **record["selector_diagnostics"],
                }
                for record in elastic_result["fold_records"]
            ],
        }

    report["mrmr_candidate_pool_sensitivity"] = sensitivity
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Updated {output} with mRMR candidate-pool sensitivity", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mrmr-candidate-sensitivity",
        action="store_true",
        help="Run only the mRMR candidate-pool sensitivity and append it to the existing results JSON.",
    )
    arguments = parser.parse_args()
    run_candidate_pool_sensitivity() if arguments.mrmr_candidate_sensitivity else main()
    FoldLocalVarianceScreen,
