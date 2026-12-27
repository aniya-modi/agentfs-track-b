"""Compare M4 and M6 coverage designs with shared nested CV splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from agentfs.coverage_greedy import CoverageGreedySelector
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.research_cache import CachedSupportSelector
from agentfs.kegg import build_kegg_incidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Golub", "GSE2034", "GSE2603", "GSE37250", "GSE42568"], default="Golub")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/results/coverage_designs"))
    args = parser.parse_args()
    if args.dataset == "Golub":
        frame = pd.read_csv("data/reference/golub_hu6800.csv.gz")
        y = (frame.pop("target").astype(str) == "AML").astype(int).to_numpy()
        X = frame.to_numpy(dtype=float)
        ids = frame.columns.tolist()
        H, hashes = build_kegg_incidence(ids)
        samples = None
    else:
        from agentfs.configured_dataset import load_configured_dataset
        data = load_configured_dataset(Path("data/processed") / args.dataset / "dataset.json")
        X, y = data.expression.to_numpy(dtype=float), data.labels.to_numpy()
        ids, samples = data.expression.columns.tolist(), data.expression.index.tolist()
        H, hashes = data.incidence, data.pathway_hashes
    outer, repeats, inner = (2, 1, 2) if args.smoke else (5, 3, 3)
    splits = list(RepeatedStratifiedKFold(n_splits=outer, n_repeats=repeats, random_state=42).split(X, y))
    methods = {"m4": lambda: CoverageGreedySelector(
        H=H, top_k=50, lambda_c=0.5, relevance_mode="gene",
        weighting="sqrt", coverage_normalization="max_initial")}
    for variant in ("m6a", "m6b", "m6c"):
        methods[variant] = lambda variant=variant: DiminishingCoverageSelector(
            H=H, top_k=50, lambda_c=0.5, variant=variant,
            weighting="sqrt", coverage_normalization="max_initial")
    report = {"dataset": args.dataset, "smoke": args.smoke, "shape": list(X.shape),
              "protocol": {"outer_folds": outer, "repeats": repeats, "inner_folds": inner,
                           "k": 50, "lambda": 0.5, "weighting": "sqrt",
                           "normalization": "max_initial", "seed": 42,
                           "classifier_C_grid": [0.1, 1.0, 10.0]},
              "pathway_hashes": hashes, "methods": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.dataset}{'_smoke' if args.smoke else ''}.json"
    if path.exists() and not args.smoke:
        saved = json.loads(path.read_text())
        if saved["protocol"] != report["protocol"] or saved["pathway_hashes"] != hashes:
            raise ValueError("Existing result has a different protocol or pathway snapshot.")
        report = saved
    for name, factory in methods.items():
        if name in report["methods"]:
            continue
        print(args.dataset, name, flush=True)
        result = run_repeated_nested_cv(
            X, y, selector_factory=lambda: CachedSupportSelector(factory()), param_grid={"classifier__C": [0.1, 1.0, 10.0]},
            n_splits=outer, n_repeats=repeats, inner_splits=inner, random_state=42,
            cv_splits=splits, H=H, n_jobs=1, use_pipeline_cache=False, show_progress=False,
            feature_ids=ids, sample_ids=samples,
            experiment_metadata={"dataset_id": args.dataset, "method": name})
        records = result.pop("fold_records")
        for key in ("fold_metrics", "selector_history", "selected_indices", "accuracy_bootstrap_ci"):
            result.pop(key, None)
        result["folds"] = [{key: row[key] for key in (
            "repeat_id", "fold_id", "outer_train_indices", "outer_test_indices",
            "outer_balanced_accuracy", "outer_macro_f1", "selected_probe_ids",
            "mean_absolute_correlation", "c1", "c2", "c3")} for row in records]
        report["methods"][name] = result
        path.write_text(json.dumps(report, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()) + "\n")
    reference = report["methods"]["m4"]["folds"]
    for method in report["methods"].values():
        for a, b in zip(reference, method["folds"]):
            assert a["outer_train_indices"] == b["outer_train_indices"]
            assert a["outer_test_indices"] == b["outer_test_indices"]
            assert len(b["selected_probe_ids"]) == 50
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
