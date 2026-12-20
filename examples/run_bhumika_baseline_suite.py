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
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))

from agentfs.baseline_selectors import (
    ElasticNetSelector,
    FoldLocalVarianceScreen,
    LassoSelector,
    MRMRSelector,
    PairwiseGraphSelector,
    RandomForestImportanceSelector,
    ReliefFSelector,
    SVMRFESelector,
)
from agentfs.coverage_greedy import CoverageGreedySelector
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.evaluation import pathway_hit_coverage
from agentfs.hypergraph_centrality import HypergraphPropagationSelector
from agentfs.statistics import (
    bootstrap_mean_ci, corrected_resampled_t_test, critical_difference_plot,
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
        pre_cv_rows = int(len(sample_ids))
        frame = frame.drop(columns=[frame.columns[0]])
        target = frame.pop("Class").astype(str)
        X_frame = frame
        if accession == "GSE45827":
            # GEO labels are stored per sample ID after auditing the original
            # Series record. Multiple CEL arrays for one GSM are technical
            # replicates and are averaged before CV.
            gsm = sample_ids.str.extract(r"(GSM\d+)", expand=False)
            if gsm.isna().any():
                raise ValueError("CuMiDa sample names must contain GEO GSM identifiers")
            if gsm.between("GSM1116155", "GSM1116168").any():
                raise ValueError("GSE45827 cell-line arrays must be excluded from the tumor/normal task.")
            geo_labels = gsm.map(
                lambda value: "Normal"
                if 1116169 <= int(value.removeprefix("GSM")) <= 1116179
                else "Tumor"
            )
            if not np.array_equal(target.to_numpy(dtype=str), geo_labels.to_numpy(dtype=str)):
                raise ValueError("GSE45827 labels do not match the audited NCBI GEO sample groups.")
            joined = X_frame.copy()
            joined["__class"] = target.to_numpy()
            joined["__gsm"] = gsm.to_numpy()
            if (joined.groupby("__gsm")["__class"].nunique() > 1).any():
                raise ValueError("Duplicate GSM rows have conflicting class labels")
            X_frame = joined.groupby("__gsm", sort=False).mean(numeric_only=True)
            target = joined.groupby("__gsm", sort=False)["__class"].first()
            sample_ids = pd.Series(X_frame.index.astype(str), index=X_frame.index)
        X = X_frame.to_numpy(dtype=float)
        return X, target.to_numpy(), [str(col) for col in X_frame.columns], {
            "source": "CuMiDa processed microarray data via Zenodo 10.5281/zenodo.4846212",
            "accession": accession,
            "platform": "GPL571" if accession == "GSE10797" else "GPL570",
            "feature_ids": "Entrez gene identifiers carried in gene_<Entrez ID> columns",
            "pre_cv_rows": pre_cv_rows,
            "duplicates_aggregated_by_gsm": accession == "GSE45827",
            "sample_ids": sample_ids.astype(str).tolist(),
            "label_source": (
                "NCBI GEO GSE45827 sample titles: GSM1116169-GSM1116179 Normal; "
                "all other represented non-cell-line GSMs are tumor"
                if accession == "GSE45827" else "CuMiDa Class column"
            ),
            "label_source_url": (
                "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE45827"
                if accession == "GSE45827" else None
            ),
            "geo_label_audit": (
                {
                    "status": "labels corrected from NCBI GEO sample titles",
                    "normal_gsm_range": ["GSM1116169", "GSM1116179"],
                    "represented_samples_after_technical_replicate_aggregation": 136,
                    "tumor_samples": 125,
                    "normal_samples": 11,
                    "duplicate_gsm_groups_averaged": 22,
                    "cell_line_gsm_samples_present": 0,
                }
                if accession == "GSE45827" else None
            ),
        }
    if name == "golub":
        path = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
        frame = pd.read_csv(path, compression="gzip")
        target = frame.pop("target").astype(str)
        if not set(target).issubset({"ALL", "AML"}):
            raise ValueError("Unexpected Golub labels in the 7,129-probe reference.")
        sample_ids = [f"Golub_Merge_row_{index + 1:03d}" for index in range(len(frame))]
        return frame.to_numpy(dtype=float), target.map({"ALL": 0, "AML": 1}).to_numpy(), [str(col) for col in frame.columns], {
            "source": "data/reference/golub_hu6800.csv.gz",
            "input_path": "data/reference/golub_hu6800.csv.gz",
            "platform": "GPL80",
            "feature_ids": "all 7,129 original GPL80 probe IDs",
            "sample_id_policy": "stable row IDs; source matrix has no explicit sample accession column",
            "sample_ids": sample_ids,
        }
    frame = pd.read_csv(PROJECT_ROOT / "data/processed" / f"{name}_processed.csv")
    target = frame.pop("target")
    if name == "golub":
        y = (target.astype(str) == "AML").astype(int).to_numpy()
    else:
        y = target.to_numpy()
    sample_ids = [f"{name}_row_{index + 1:03d}" for index in range(len(frame))]
    return frame.to_numpy(dtype=float), y, [str(col) for col in frame.columns], {
        "source": "project processed dataset",
        "input_path": str((PROJECT_ROOT / "data/processed" / f"{name}_processed.csv").relative_to(PROJECT_ROOT)),
        "platform": "unknown",
        "feature_ids": "unverified att_* positions",
        "sample_id_policy": "stable row IDs; processed matrix has no explicit sample accession column",
        "sample_ids": sample_ids,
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
        "F-score": lambda: SelectKBest(score_func=f_classif, k=50),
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
        methods["M4 Normalised"] = lambda: CoverageGreedySelector(
            H=H, top_k=50, lambda_c=0.5, relevance_mode="gene",
            weighting="sqrt", coverage_normalization="max_initial",
        )
        methods["M6a"] = lambda: DiminishingCoverageSelector(
            H=H, top_k=50, lambda_c=0.5, variant="m6a",
            weighting="sqrt", coverage_normalization="max_initial",
        )
        methods["M6b"] = lambda: DiminishingCoverageSelector(
            H=H, top_k=50, lambda_c=0.5, variant="m6b",
            weighting="sqrt", coverage_normalization="max_initial",
        )
    return methods


def main(dataset_filter: str | None = None):
    output = PROJECT_ROOT / "data/results/bhumika_baseline_suite.json"
    if dataset_filter and output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        for previous_dataset in report.get("datasets", {}).values():
            previous_dataset.get("methods", {}).pop("Pathway group lasso", None)
    else:
        report = {
            "status": "exploratory_available_processed_datasets",
            "datasets": {},
            "paired_tests": {},
        }
    report["design"] = {
            "cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42; explicit shared split list",
            "splits": 15,
            "classifier": "median imputation, selector, standard scaling, balanced logistic regression C=1",
            "selected_features": 50,
            "reduction_ratio": "1 - 50 / p",
            "runtime": "Per outer split includes preprocessing, selector, classifier fit and prediction",
            "bootstrap_ci": "percentile bootstrap over outer-split scores; descriptive because repeated folds overlap",
            "corrected_t": "Nadeau-Bengio corrected resampled t on balanced accuracy; test/train ratio 0.25 for 5-fold CV",
            "primary_comparison_metric": "balanced accuracy",
            "prediction_export": "Every fold stores train/test sample IDs, true labels, predicted labels, and row indices.",
            "pathway_metrics": "C1/C2/C3 are fractions of the dataset-available KEGG pathways hit by at least 1/2/3 selected genes; selected-feature KEGG annotation rate is reported separately.",
    }
    report["excluded_method_notes"] = {
        "Pathway group lasso": (
            "Not included in the harmonized external-baseline plus M4/M6 comparison. "
            "The current implementation did not finish its first full-7,129-probe Golub fold "
            "within several minutes, so no mixed-universe group-lasso results are reported."
        )
    }
    dataset_names = ("golub", "colon", "cumida_GSE10797", "cumida_GSE45827")
    if dataset_filter:
        dataset_names = (dataset_filter,)
    for dataset in dataset_names:
        X, y, feature_ids, dataset_info = load_dataset(dataset)
        dataset_info["candidate_feature_universe"] = (
            "all 7,129 original probes; no variance screen" if dataset == "golub"
            else "fold-local top-variance screen to 1,000 candidates" if dataset.startswith("cumida_")
            else "all 1,000 processed features"
        )
        sample_ids = [str(value) for value in dataset_info["sample_ids"]]
        if len(sample_ids) != X.shape[0] or len(set(sample_ids)) != len(sample_ids):
            raise ValueError(f"{dataset}: sample IDs are missing or non-unique after data preparation.")
        cv_splits = [
            (train.astype(int), test.astype(int))
            for train, test in RepeatedStratifiedKFold(
                n_splits=5, n_repeats=3, random_state=42
            ).split(X, y)
        ]
        split_manifest = {
            "dataset": dataset,
            "sample_ids": sample_ids,
            "sample_labels": [str(value) for value in y],
            "outer_cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42",
            "split_order": "repeat-major; fold 1 through 5 within each repeat",
            "splits": [
                {
                    "split": index + 1,
                    "repeat": index // 5 + 1,
                    "fold_in_repeat": index % 5 + 1,
                    "train_indices": train.tolist(),
                    "test_indices": test.tolist(),
                    "train_sample_ids": [sample_ids[int(row)] for row in train],
                    "test_sample_ids": [sample_ids[int(row)] for row in test],
                }
                for index, (train, test) in enumerate(cv_splits)
            ],
        }
        manifest_payload = json.dumps(split_manifest, sort_keys=True, separators=(",", ":"))
        split_manifest["sha256"] = sha256(manifest_payload.encode()).hexdigest()
        manifest_name = "golub_7129_split_manifest.json" if dataset == "golub" else f"split_manifest_{dataset}.json"
        manifest_path = PROJECT_ROOT / "data/results" / manifest_name
        manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
        dataset_info.pop("sample_ids")
        dataset_info["split_manifest"] = str(manifest_path.relative_to(PROJECT_ROOT))
        dataset_info["split_manifest_sha256"] = split_manifest["sha256"]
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
                if dataset.startswith("cumida_") and X.shape[1] > 1000 else factory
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
                cv_splits=cv_splits,
                sample_ids=sample_ids,
                n_jobs=1,
            )
            result = results[method]
            print(
                f"  Accuracy={result['mean_accuracy']:.4f}; Macro-F1={result['mean_macro_f1']:.4f}; "
                f"KSI={result['kuncheva_stability']:.4f}; Nogueira={result['nogueira_stability']:.4f}; "
                f"runtime={np.sum(result['fold_runtime_seconds']):.1f}s", flush=True,
            )

        summary = {}
        for method, result in results.items():
            accuracy_values = result["fold_accuracy"].tolist()
            balanced_values = result["fold_balanced_accuracy"].tolist()
            macro_values = result["fold_macro_f1"].tolist()
            summary[method] = {
                "mean_accuracy": result["mean_accuracy"],
                "std_accuracy": result["std_accuracy"],
                "accuracy_bootstrap_ci": bootstrap_mean_ci(accuracy_values),
                "mean_balanced_accuracy": result["mean_balanced_accuracy"],
                "std_balanced_accuracy": result["std_balanced_accuracy"],
                "balanced_accuracy_bootstrap_ci": bootstrap_mean_ci(balanced_values),
                "mean_macro_f1": result["mean_macro_f1"],
                "std_macro_f1": result["std_macro_f1"],
                "macro_f1_bootstrap_ci": bootstrap_mean_ci(macro_values),
                "jaccard_stability": result["jaccard_stability"],
                "kuncheva_stability": result["kuncheva_stability"],
                "nogueira_stability": result["nogueira_stability"],
                "mean_selected_feature_redundancy": result["mean_absolute_correlation"],
                "total_elapsed_seconds": float(np.sum(result["fold_runtime_seconds"])),
                "kuncheva_comparable_pairs": None,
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
                    "selected_pathway_coverage": record.get("c1"),
                    "best_params": {
                        "classifier__C": record["selected_classifier_c"]
                    },
                    "selected_indices": record["selected_feature_indices"],
                    "selected_feature_ids": record["selected_probe_ids"],
                    "outer_train_indices": record["outer_train_indices"],
                    "outer_test_indices": record["outer_test_indices"],
                    "outer_train_sample_ids": record["outer_train_sample_ids"],
                    "outer_test_sample_ids": record["outer_test_sample_ids"],
                    "true_labels": record["true_labels"],
                    "predicted_labels": record["predicted_labels"],
                    "prediction_records": record["prediction_records"],
                    "pathway_C1": record.get("c1"),
                    "pathway_C2": record.get("c2"),
                    "pathway_C3": record.get("c3"),
                    "selected_feature_kegg_annotation_rate": (
                        float(np.mean(np.asarray(H[record["selected_feature_indices"]].sum(axis=1)).ravel() > 0))
                        if H is not None else None
                    ),
                }
                for index, record in enumerate(result["fold_records"])
            ]
            # Fixed top-k means the reduction ratio is identical across splits.
            summary[method]["feature_reduction_ratio"] = float(1 - 50 / X.shape[1])
            if H is not None:
                summary[method]["mean_selected_pathway_coverage"] = float(np.mean([
                    fold["pathway_C1"] for fold in summary[method]["fold_metrics"]
                ]))
                summary[method]["mean_pathway_C2"] = float(np.mean([
                    fold["pathway_C2"] for fold in summary[method]["fold_metrics"]
                ]))
                summary[method]["mean_pathway_C3"] = float(np.mean([
                    fold["pathway_C3"] for fold in summary[method]["fold_metrics"]
                ]))
                summary[method]["mean_selected_feature_kegg_annotation_rate"] = float(np.mean([
                    fold["selected_feature_kegg_annotation_rate"]
                    for fold in summary[method]["fold_metrics"]
                ]))
        report["datasets"][dataset] = {
            "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "class_counts": {str(label): int(count) for label, count in zip(*np.unique(y, return_counts=True))},
            "feature_set_sha256": sha256("\n".join(feature_ids).encode()).hexdigest(),
            "input_sha256": sha256((
                PROJECT_ROOT / dataset_info["input_path"]
                if dataset_info.get("input_path") else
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

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []
    for dataset, dataset_result in report["datasets"].items():
        for method, result in dataset_result["methods"].items():
            rows.append({
                "dataset": {
                    "golub": "Golub",
                    "colon": "Colon",
                    "cumida_GSE10797": "GSE10797",
                    "cumida_GSE45827": "GSE45827",
                }.get(dataset, dataset),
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
                "mean_selected_pathway_coverage": result.get("mean_selected_pathway_coverage"),
                "pathway_C1": result.get("mean_selected_pathway_coverage"),
                "pathway_C2": result.get("mean_pathway_C2"),
                "pathway_C3": result.get("mean_pathway_C3"),
                "selected_feature_kegg_annotation_rate": result.get(
                    "mean_selected_feature_kegg_annotation_rate"
                ),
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


def run_candidate_pool_sensitivity(dataset_filter: str | None = None):
    """Evaluate mRMR MI-prefilter sizes on the shared repeated-CV splits."""
    from agentfs.statistics import corrected_resampled_t_test, holm_adjust

    output = PROJECT_ROOT / "data/results/bhumika_baseline_suite.json"
    report = json.loads(output.read_text(encoding="utf-8"))
    pool_sizes = (50, 100, 250, 500)
    sensitivity: dict[str, object] = report.get("mrmr_candidate_pool_sensitivity", {
        "protocol": {
            "outer_cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42",
            "classifier": "median imputation, selector, standard scaling, balanced LogisticRegression C=1",
            "selected_features": 50,
            "pool_sizes": list(pool_sizes),
            "feature_universe": "Golub: all 7,129 probes with no variance screen; Colon: processed 1,000 features; CuMiDa: training-fold-only top-variance screen to 1,000 candidates",
            "interpretation": "Exploratory candidate-pool sensitivity; pool 50 reduces mRMR to MI-prefilter ranking because k=50.",
        },
        "datasets": {},
    })

    datasets_to_run = (dataset_filter,) if dataset_filter else (
        "golub", "colon", "cumida_GSE10797", "cumida_GSE45827"
    )
    for dataset in datasets_to_run:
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
    parser.add_argument(
        "--dataset",
        choices=("golub", "colon", "cumida_GSE10797", "cumida_GSE45827"),
        help="Rerun one dataset and replace only its result block in the existing baseline JSON.",
    )
    arguments = parser.parse_args()
    run_candidate_pool_sensitivity(arguments.dataset) if arguments.mrmr_candidate_sensitivity else main(arguments.dataset)
    FoldLocalVarianceScreen,
