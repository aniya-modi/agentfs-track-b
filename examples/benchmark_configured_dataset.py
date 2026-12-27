"""Run leakage-safe selector benchmarks from a dataset input-contract JSON."""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.configured_dataset import load_configured_dataset
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import kuncheva_stability_index, run_repeated_nested_cv
from agentfs.hypergraph_centrality import HypergraphCentralitySelector


def main() -> None:
    # Quantile bins collapse for tied probes; sklearn emits one warning per
    # feature per fit. These expected warnings can overwhelm notebook terminals.
    warnings.filterwarnings("ignore", message="Bins whose width are too small.*", category=UserWarning)
    warnings.filterwarnings("ignore", message="Feature .* is constant and will be replaced with 0.*", category=UserWarning)
    warnings.filterwarnings("ignore", message="Features .* are constant.*", category=UserWarning)
    warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Dataset JSON input contract.")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel outer folds.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed selectors from the partial report.")
    args = parser.parse_args()

    config_path = args.config.resolve()
    dataset = load_configured_dataset(
        config_path, outer_splits=args.outer_splits, inner_splits=args.inner_splits
    )
    config = dataset.config
    base_dir = config_path.parent
    expression, labels, input_report = dataset.expression, dataset.labels, dataset.input_report
    spec, annotation_hash = dataset.annotation, dataset.annotation_sha256
    probe_ids = [str(value) for value in expression.columns]
    coverage, incidence, pathway_hashes = dataset.coverage, dataset.incidence, dataset.pathway_hashes

    X = expression.to_numpy(dtype=float)
    y = labels.to_numpy()
    top_k = sorted({min(50, X.shape[1]), min(100, X.shape[1])})
    pool = min(500, X.shape[1])
    splits = list(RepeatedStratifiedKFold(
        n_splits=args.outer_splits, n_repeats=args.repeats, random_state=args.seed
    ).split(X, y))
    experiments = {
        "univariate_f_score": (
            lambda: SelectKBest(score_func=f_classif, k=top_k[0]),
            {"selector__k": top_k, "classifier__C": [0.1, 1.0, 10.0]},
        ),
        "hypergraph_centrality": (
            lambda: HypergraphCentralitySelector(H=incidence, top_k=top_k[0]),
            {
                "selector__top_k": top_k,
                "selector__spectral_weight": [0.2, 0.4],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "mrmr": (
            lambda: MRMRSelector(top_k=top_k[0], candidate_pool=pool),
            {
                "selector__top_k": top_k,
                "selector__candidate_pool": [pool],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "lasso": (
            lambda: LassoSelector(top_k=top_k[0]),
            {
                "selector__top_k": top_k,
                "selector__C": [0.5, 1.0],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
    }
    if not incidence.nnz:
        experiments.pop("hypergraph_centrality")
    else:
        for variant in ("m6b", "m6c"):
            experiments[variant] = (
                lambda variant=variant: DiminishingCoverageSelector(
                    H=incidence, top_k=top_k[0], variant=variant,
                    weighting="sqrt", coverage_normalization="max_initial",
                ),
                {
                    "selector__top_k": top_k,
                    "selector__lambda_c": [0.0, 0.5],
                    "classifier__C": [0.1, 1.0, 10.0],
                },
            )

    report: dict[str, Any] = {
        "dataset_id": config.get("dataset_id"),
        "platform_id": config.get("platform_id"),
        "input": input_report.to_dict(),
        "annotation": {
            "source": spec.source,
            "source_release": spec.source_release,
            "source_url": spec.source_url,
            "sha256": annotation_hash,
            "coverage": {key: value for key, value in coverage.items()
                         if key not in {"unmapped_feature_ids", "ambiguous_feature_ids"}},
        },
        "pathway_incidence": {
            "shape": list(incidence.shape),
            "memberships": int(incidence.nnz),
            "snapshot_sha256": pathway_hashes,
        },
        "protocol": {
            "outer_splits": args.outer_splits,
            "repeats": args.repeats,
            "inner_splits": args.inner_splits,
            "selection_and_scaling_fit_inside_each_training_fold": True,
            "outer_splits_by_sample_id": [
                {"train": expression.index[train].tolist(), "test": expression.index[test].tolist()}
                for train, test in splits
            ],
            "pathway_selectors_skipped": not bool(incidence.nnz),
            "classifier": "class-weighted logistic regression",
            "scoring_for_inner_tuning": "balanced_accuracy",
        },
        "selectors": {},
    }
    partial = args.report or base_dir / "selector_benchmark.json"
    partial = partial.with_suffix(".partial.json")
    if args.resume and partial.exists():
        previous = json.loads(partial.read_text(encoding="utf-8"))
        for key in ("dataset_id", "platform_id", "input", "annotation", "pathway_incidence", "protocol"):
            old = dict(previous[key]) if isinstance(previous[key], dict) else previous[key]
            new = dict(report[key]) if isinstance(report[key], dict) else report[key]
            if key == "annotation":
                old.pop("id_report", None)
            if old != json.loads(json.dumps(new)):
                raise ValueError(f"Cannot resume: {key} differs from the current configuration.")
        report["selectors"] = previous["selectors"]
    for name, (selector_factory, grid) in experiments.items():
        if name in report["selectors"]:
            continue
        print(f"Running {name} on {config['dataset_id']}...")
        result = run_repeated_nested_cv(
            X,
            y,
            selector_factory=selector_factory,
            param_grid=grid,
            n_splits=args.outer_splits,
            n_repeats=args.repeats,
            inner_splits=args.inner_splits,
            random_state=args.seed,
            cv_splits=splits,
            H=incidence,
            feature_ids=probe_ids,
            sample_ids=expression.index.tolist(),
            experiment_metadata={"dataset_id": config["dataset_id"], "method": name},
            n_jobs=args.jobs,
            parallel_backend="threading",
            use_pipeline_cache=False,
            show_progress=False,
        )
        selected_sets = result.pop("selected_indices")
        selection_counts: Counter[int] = Counter(
            int(index) for selected in selected_sets for index in selected
        )
        result["kuncheva_stability"] = kuncheva_stability_index(
            selected_sets, n_total_features=X.shape[1]
        )
        result["top_selected_features"] = [
            {
                "feature_id": probe_ids[index],
                "selected_outer_folds": count,
                "selection_frequency": count / len(selected_sets),
            }
            for index, count in selection_counts.most_common(25)
        ]
        # Fold records retain held-out predictions, metrics and selected IDs.
        # Full per-feature scores and greedy histories are large and unnecessary
        # for the cross-dataset summary.
        for record in result["fold_records"]:
            record.pop("feature_relevance_scores", None)
        result.pop("fold_metrics", None)
        result.pop("selector_history", None)
        report["selectors"][name] = result
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(
            json.dumps(report, indent=2, default=_json_value) + "\n", encoding="utf-8"
        )

    report_path = args.report or base_dir / "selector_benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path = report_path.with_suffix(".annotation_ids.json")
    mapping_path.write_text(json.dumps({
        "unmapped_feature_ids": coverage["unmapped_feature_ids"],
        "ambiguous_feature_ids": coverage["ambiguous_feature_ids"],
    }, indent=2) + "\n", encoding="utf-8")
    report["annotation"]["id_report"] = mapping_path.name
    report_path.write_text(json.dumps(report, indent=2, default=_json_value) + "\n", encoding="utf-8")
    markdown_path = report_path.with_suffix(".md")
    lines = [
        f"# Selector benchmark: {report['dataset_id']}",
        "",
        f"**Platform:** {report['platform_id']}",
        f"**Input:** {input_report.n_samples} samples × {input_report.n_features} features; classes `{input_report.class_counts}`",
        f"**CV:** {args.outer_splits} outer folds × {args.repeats} repeats; {args.inner_splits} inner folds.",
        f"**Annotation coverage:** {coverage['mapped_features']}/{coverage['total_features']} ({coverage['coverage_fraction']:.1%}); {coverage['ambiguous_features']} ambiguous.",
        "",
        "| Selector | Accuracy | Balanced accuracy | Macro-F1 | Jaccard stability | Kuncheva stability |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in report["selectors"].items():
        lines.append(
            f"| {name} | {result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f} | "
            f"{result['mean_balanced_accuracy']:.4f} ± {result['std_balanced_accuracy']:.4f} | "
            f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f} | "
            f"{result['jaccard_stability']:.4f} | {result['kuncheva_stability']:.4f} |"
        )
    lines.extend(["", "This is an exploratory within-cohort nested-CV estimate, not external or clinical validation."])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Reports: {report_path} and {markdown_path}")
    report_path.with_suffix(".partial.json").unlink(missing_ok=True)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
