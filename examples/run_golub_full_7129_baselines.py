"""Rerun the Bhumika baseline suite on all original Golub Hu6800 probes."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from agentfs.evaluation import run_repeated_nested_cv
from agentfs.statistics import bootstrap_mean_ci, corrected_resampled_t_test, holm_adjust
from run_bhumika_baseline_suite import method_factories
from run_month4_benchmark import build_kegg_incidence, KEGG_SNAPSHOT_PATH


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main() -> None:
    raw_path = ROOT / "data/reference/golub_hu6800.csv.gz"
    frame = pd.read_csv(raw_path, compression="gzip")
    if "target" not in frame:
        raise ValueError("Golub reference is missing its target column")
    target = frame.pop("target").astype(str)
    unknown = set(target) - {"ALL", "AML"}
    if unknown:
        raise ValueError(f"Unexpected Golub labels: {sorted(unknown)}")
    y = target.map({"ALL": 0, "AML": 1}).to_numpy(dtype=int)
    sample_ids = [f"Golub_Merge_row_{index + 1:03d}" for index in range(len(frame))]
    feature_ids = [str(column) for column in frame.columns]
    X = frame.to_numpy(dtype=float)
    if X.shape != (72, 7129) or len(set(feature_ids)) != 7129:
        raise ValueError(f"Expected 72 x 7,129 unique probes; got {X.shape}")

    H = build_kegg_incidence(feature_ids)
    if H.shape[0] != X.shape[1]:
        raise ValueError("The pathway matrix does not align with all 7,129 probes")

    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    cv_splits = [
        (train.astype(int), test.astype(int))
        for train, test in splitter.split(X, y)
    ]
    split_manifest = {
        "dataset": "Golub_Merge",
        "input_rows": "row indices in data/reference/golub_hu6800.csv.gz order",
        "sample_row_ids": [
            sample_id for sample_id in sample_ids
        ],
        "sample_labels": target.tolist(),
        "candidate_feature_count": int(X.shape[1]),
        "feature_ids_sha256": hashlib.sha256("\n".join(feature_ids).encode()).hexdigest(),
        "label_encoding": {"ALL": 0, "AML": 1},
        "outer_cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42",
        "splits": [
            {
                "fold": i,
                "repeat": (i - 1) // 5 + 1,
                "fold_in_repeat": (i - 1) % 5 + 1,
                "train_indices": train.tolist(),
                "test_indices": test.tolist(),
                "train_sample_ids": [sample_ids[int(index)] for index in train],
                "test_sample_ids": [sample_ids[int(index)] for index in test],
            }
            for i, (train, test) in enumerate(cv_splits, start=1)
        ],
    }
    split_payload = json.dumps(split_manifest, sort_keys=True, separators=(",", ":"))
    split_manifest["sha256"] = hashlib.sha256(split_payload.encode()).hexdigest()
    manifest_path = ROOT / "data/results/golub_7129_split_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    methods = method_factories("golub", H)
    report = {
        "status": "completed",
        "dataset": "Golub_Merge",
        "input_path": str(raw_path.relative_to(ROOT)),
        "input_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "class_counts": {"ALL": int(np.sum(y == 0)), "AML": int(np.sum(y == 1))},
        "feature_ids_sha256": split_manifest["feature_ids_sha256"],
        "feature_universe": "all 7,129 original Hu6800 probe IDs; no global or fold-local variance screen",
        "preprocessing": "original Golub_Merge reference values; median imputation and selector fitting are training-fold local; classifier scaling is fit inside each training fold",
        "hypergraph": {
            "shape": list(H.shape),
            "memberships": int(H.nnz),
            "kegg_snapshot": str(KEGG_SNAPSHOT_PATH.relative_to(ROOT)),
        },
        "split_manifest": str(manifest_path.relative_to(ROOT)),
        "split_manifest_sha256": split_manifest["sha256"],
        "methods": {},
        "paired_tests_balanced_accuracy": [],
    }
    output_json = ROOT / "data/results/golub_full_7129_baseline_suite.json"

    successful: dict[str, dict] = {}
    for name, factory in methods.items():
        print(f"Running {name} on {X.shape[0]} x {X.shape[1]} features", flush=True)
        try:
            result = run_repeated_nested_cv(
                X,
                y,
                factory,
                param_grid={"classifier__C": [1.0]},
                n_splits=5,
                n_repeats=3,
                inner_splits=3,
                random_state=42,
                feature_ids=feature_ids,
                H=H,
                cv_splits=cv_splits,
                sample_ids=sample_ids,
                n_jobs=1,
            )
            successful[name] = result
            report["methods"][name] = result
            print(
                f"  BA={result['mean_balanced_accuracy']:.4f}; "
                f"Macro-F1={result['mean_macro_f1']:.4f}; "
                f"Kuncheva={result['kuncheva_stability']:.4f}; "
                f"runtime={sum(result['fold_runtime_seconds']):.1f}s",
                flush=True,
            )
        except Exception as exc:
            report["methods"][name] = {"status": "failed", "error": repr(exc)}
            print(f"  FAILED: {exc!r}", flush=True)
        # Checkpoint every completed selector so a later slow or failing method
        # cannot discard already computed fold-level outputs.
        report["status"] = "running"
        output_json.write_text(
            json.dumps(report, indent=2, default=json_default), encoding="utf-8"
        )

    comparisons = []
    raw_p = []
    names = list(successful)
    for i, method_a in enumerate(names):
        for method_b in names[i + 1:]:
            scores_a = [fold["outer_balanced_accuracy"] for fold in successful[method_a]["fold_records"]]
            scores_b = [fold["outer_balanced_accuracy"] for fold in successful[method_b]["fold_records"]]
            comparison = corrected_resampled_t_test(
                scores_a, scores_b, test_train_ratio=0.25
            )
            comparisons.append({"method_a": method_a, "method_b": method_b, **comparison})
            raw_p.append(comparison["p_value"])
    for comparison, adjusted in zip(comparisons, holm_adjust(raw_p)):
        comparison["p_adjusted_holm"] = adjusted
    report["paired_tests_balanced_accuracy"] = comparisons

    output_csv = ROOT / "data/results/golub_full_7129_summary.csv"
    report["status"] = "completed"
    output_json.write_text(json.dumps(report, indent=2, default=json_default), encoding="utf-8")
    rows = []
    for name, result in successful.items():
        rows.append({
            "dataset": "Golub_Merge",
            "samples": X.shape[0],
            "features": X.shape[1],
            "method": name,
            "accuracy_mean": result["mean_accuracy"],
            "balanced_accuracy_mean": result["mean_balanced_accuracy"],
            "balanced_accuracy_ci_low": bootstrap_mean_ci(result["fold_balanced_accuracy"])[0],
            "balanced_accuracy_ci_high": bootstrap_mean_ci(result["fold_balanced_accuracy"])[1],
            "macro_f1_mean": result["mean_macro_f1"],
            "macro_f1_ci_low": bootstrap_mean_ci(result["fold_macro_f1"])[0],
            "macro_f1_ci_high": bootstrap_mean_ci(result["fold_macro_f1"])[1],
            "feature_reduction_ratio": 1 - 50 / X.shape[1],
            "mean_feature_redundancy": result["mean_absolute_correlation"],
            "pathway_C1": float(np.mean([fold["c1"] for fold in result["fold_records"]])),
            "pathway_C2": float(np.mean([fold["c2"] for fold in result["fold_records"]])),
            "pathway_C3": float(np.mean([fold["c3"] for fold in result["fold_records"]])),
            "selected_feature_kegg_annotation_rate": float(np.mean([
                1.0 - fold["unannotated_gene_proportion"]
                for fold in result["fold_records"]
            ])),
            "jaccard_stability": result["jaccard_stability"],
            "kuncheva_stability": result["kuncheva_stability"],
            "nogueira_stability": result["nogueira_stability"],
            "runtime_seconds": float(np.sum(result["fold_runtime_seconds"])),
        })
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["method", "status"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output_json.relative_to(ROOT)} and {output_csv.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
