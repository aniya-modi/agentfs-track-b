"""Replicate fixed M6b and M6c with matched folds across the five priority cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold

from agentfs.configured_dataset import load_configured_dataset
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.kegg import build_kegg_incidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["Golub", "GSE42568", "GSE37250", "GSE2034", "GSE2603"])
    parser.add_argument("--output", type=Path, default=Path("data/results/fixed_m6"))
    args = parser.parse_args()
    if args.dataset == "Golub":
        frame = pd.read_csv("data/reference/golub_hu6800.csv.gz")
        labels = (frame.pop("target").astype(str) == "AML").astype(int).to_numpy()
        expression = frame
        H, hashes = build_kegg_incidence(list(expression.columns))
        sample_ids = None
        platform = "GPL80"
    else:
        data = load_configured_dataset(Path("data/processed") / args.dataset / "dataset.json",
                                       outer_splits=5, inner_splits=3)
        expression, labels, H, hashes = data.expression, data.labels.to_numpy(), data.incidence, data.pathway_hashes
        sample_ids = expression.index.tolist()
        platform = data.annotation.platform_id
    X = expression.to_numpy(dtype=float)
    feature_ids = expression.columns.tolist()
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(X, labels))
    methods = {"f_score": (lambda: SelectKBest(f_classif, k=50), {"selector__k": [50]})}
    for variant in ("m6b", "m6c"):
        methods[variant] = (
            lambda variant=variant: DiminishingCoverageSelector(
                H=H, top_k=50, lambda_c=0.5, variant=variant,
                weighting="sqrt", coverage_normalization="max_initial"),
            {"selector__top_k": [50], "selector__lambda_c": [0.5]},
        )
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / (args.dataset + ".json")
    report = {"dataset_id": args.dataset, "platform": platform, "shape": list(X.shape),
              "protocol": {"k": 50, "lambda_c": 0.5, "weighting": "sqrt",
                           "coverage_normalization": "max_initial", "outer_folds": 5,
                           "repeats": 3, "inner_folds": 3, "seed": 42,
                           "classifier_C_grid": [0.1, 1.0, 10.0],
                           "sample_id_mode": "row_order" if sample_ids is None else "explicit"},
              "pathway_hashes": hashes, "selectors": {}}
    for name, (factory, grid) in methods.items():
        if name in report["selectors"]:
            continue
        print(args.dataset, name, flush=True)
        result = run_repeated_nested_cv(
            X, labels, selector_factory=factory,
            param_grid={**grid, "classifier__C": [0.1, 1.0, 10.0]},
            n_splits=5, n_repeats=3, inner_splits=3, random_state=42, cv_splits=folds,
            H=H, n_jobs=1, use_pipeline_cache=False, show_progress=False,
            feature_ids=feature_ids, sample_ids=sample_ids,
            experiment_metadata={"dataset_id": args.dataset, "method": name})
        records = result.pop("fold_records")
        result.pop("fold_metrics", None)
        result.pop("selector_history", None)
        result.pop("selected_indices", None)
        result.pop("accuracy_bootstrap_ci", None)
        result["mean_c1_c2_c3"] = [float(np.mean([r[key] for r in records])) for key in ("c1", "c2", "c3")]
        result["folds"] = [{key: r[key] for key in ("repeat_id", "fold_id", "outer_balanced_accuracy",
                            "outer_macro_f1", "outer_accuracy", "selected_probe_ids",
                            "outer_train_indices", "outer_test_indices", "c1", "c2", "c3")} for r in records]
        report["selectors"][name] = result
        output.write_text(json.dumps(report, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()) + "\n")


if __name__ == "__main__":
    main()
