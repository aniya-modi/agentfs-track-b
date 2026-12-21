"""Run leakage-safe selector benchmarks from a dataset input-contract JSON."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_selection import SelectKBest, f_classif

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.dataset_input import load_expression_dataset
from agentfs.evaluation import kuncheva_stability_index, run_repeated_nested_cv
from agentfs.hypergraph_centrality import HypergraphCentralitySelector
from agentfs.kegg import build_kegg_incidence
from agentfs.platform_annotations import load_registered_annotation, summarize_annotation_coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Dataset JSON input contract.")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent
    expression, labels, input_report = load_expression_dataset(
        base_dir / config["expression_file"],
        sample_id_column=config.get("sample_id_column", "sample_id"),
        labels_path=base_dir / config["labels_file"],
        labels_id_column=config.get("labels_id_column", "sample_id"),
        label_column=config.get("label_column", "label"),
        dataset_id=config.get("dataset_id"),
        modality=config.get("modality", "microarray"),
        organism=config.get("organism"),
        platform=config.get("platform_id"),
        expression_scale=config.get("expression_type"),
        preprocessing_description="; ".join(
            config.get("preprocessing", {}).get("performed_by_source", [])
        ),
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )
    annotation, spec, annotation_hash = load_registered_annotation(config["platform_id"])
    probe_ids = [str(value) for value in expression.columns]
    coverage = summarize_annotation_coverage(probe_ids, annotation)
    incidence, pathway_hashes = build_kegg_incidence(
        probe_ids,
        annotation_path=spec.path,
        probe_column=spec.probe_column,
        gene_symbol_column=spec.gene_symbol_column,
    )

    X = expression.to_numpy(dtype=float)
    y = labels.to_numpy()
    top_k = sorted({min(50, X.shape[1]), min(100, X.shape[1])})
    pool = min(500, X.shape[1])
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

    report: dict[str, Any] = {
        "dataset_id": config.get("dataset_id"),
        "platform_id": config.get("platform_id"),
        "input": input_report.to_dict(),
        "annotation": {
            "source": spec.source,
            "source_release": spec.source_release,
            "source_url": spec.source_url,
            "sha256": annotation_hash,
            "coverage": {key: value for key, value in coverage.items() if key != "unmapped_feature_ids"},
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
            "classifier": "class-weighted logistic regression",
            "scoring_for_inner_tuning": "balanced_accuracy",
        },
        "selectors": {},
    }
    for name, (selector_factory, grid) in experiments.items():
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
        report["selectors"][name] = result

    report_path = args.report or base_dir / "selector_benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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


if __name__ == "__main__":
    main()
