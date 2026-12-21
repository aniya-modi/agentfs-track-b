"""Evaluate feature selectors on held-out sites from a dataset config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.dataset_input import load_expression_dataset
from agentfs.evaluation import run_leave_one_group_out_nested_cv
from agentfs.hypergraph_centrality import HypergraphCentralitySelector
from agentfs.kegg import build_kegg_incidence
from agentfs.platform_annotations import load_registered_annotation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Dataset JSON input contract.")
    parser.add_argument(
        "--group-column",
        required=True,
        help="Sample metadata column defining held-out groups, such as geographical region.",
    )
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent
    expression, labels, _ = load_expression_dataset(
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
        outer_splits=2,
        inner_splits=args.inner_splits,
    )
    metadata_file = config.get("sample_metadata_file")
    if not metadata_file:
        parser.error("Dataset config must name a sample_metadata_file for grouped evaluation.")
    metadata_path = base_dir / metadata_file
    metadata = pd.read_csv(metadata_path, dtype={"sample_id": str})
    if "sample_id" not in metadata or args.group_column not in metadata:
        parser.error(
            f"Metadata file must contain 'sample_id' and {args.group_column!r}."
        )
    if metadata["sample_id"].duplicated().any():
        parser.error("Sample metadata contains duplicate sample IDs.")
    metadata = metadata.set_index("sample_id").reindex(expression.index)
    if metadata[args.group_column].isna().any():
        parser.error("Sample metadata must have one group value for every retained sample.")
    groups = metadata[args.group_column].to_numpy()

    _, spec, annotation_hash = load_registered_annotation(config["platform_id"])
    probe_ids = [str(value) for value in expression.columns]
    incidence, pathway_hashes = build_kegg_incidence(
        probe_ids,
        annotation_path=spec.path,
        probe_column=spec.probe_column,
        gene_symbol_column=spec.gene_symbol_column,
    )
    n_features = expression.shape[1]
    top_k = [min(50, n_features), min(100, n_features)]
    X = expression.to_numpy(dtype=float)
    y = labels.to_numpy()
    experiments = {
        "univariate_f_score": (
            lambda: SelectKBest(score_func=f_classif, k=top_k[0]),
            {"selector__k": top_k, "classifier__C": [0.1, 1.0]},
        ),
        "hypergraph_centrality": (
            lambda: HypergraphCentralitySelector(H=incidence, top_k=top_k[0]),
            {
                "selector__top_k": top_k,
                "selector__spectral_weight": [0.2, 0.4],
                "classifier__C": [0.1, 1.0],
            },
        ),
        "mrmr": (
            lambda: MRMRSelector(top_k=top_k[0], candidate_pool=min(250, n_features)),
            {
                "selector__top_k": top_k,
                "selector__candidate_pool": [min(250, n_features)],
                "classifier__C": [0.1, 1.0],
            },
        ),
        "lasso": (
            lambda: LassoSelector(top_k=top_k[0]),
            {
                "selector__top_k": top_k,
                "selector__C": [0.5, 1.0],
                "classifier__C": [0.1, 1.0],
            },
        ),
    }

    results: dict[str, Any] = {
        "dataset_id": config.get("dataset_id"),
        "platform_id": config.get("platform_id"),
        "group_column": args.group_column,
        "group_values": sorted({str(value) for value in groups}),
        "n_samples": len(labels),
        "n_features": int(n_features),
        "class_counts": {str(key): int(value) for key, value in labels.value_counts().items()},
        "protocol": (
            "Each group is held out once. The other group(s) are used for all "
            "imputation, feature selection, scaling, and inner-CV model tuning."
        ),
        "annotation_sha256": annotation_hash,
        "pathway_snapshot_sha256": pathway_hashes,
        "pathway_incidence_shape": list(incidence.shape),
        "pathway_memberships": int(incidence.nnz),
        "selectors": {},
    }
    for name, (selector_factory, grid) in experiments.items():
        print(f"Evaluating {name} with leave-one-{args.group_column}-out nested CV...")
        result = run_leave_one_group_out_nested_cv(
            X,
            y,
            groups,
            selector_factory=selector_factory,
            param_grid=grid,
            inner_splits=args.inner_splits,
        )
        for group_result in result["groups"]:
            group_result["selected_feature_ids"] = [
                probe_ids[index] for index in group_result.pop("selected_indices")
            ]
        results["selectors"][name] = result

    report_path = args.report or base_dir / "site_transfer_results.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    markdown_path = report_path.with_suffix(".md")
    lines = [
        f"# Site-transfer evaluation: {results['dataset_id']}",
        "",
        f"**Groups:** {', '.join(results['group_values'])}",
        f"**Protocol:** {results['protocol']}",
        "",
        "| Selector | Mean accuracy | Mean balanced accuracy | Mean macro-F1 | Jaccard across site-specific selections |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results["selectors"].items():
        lines.append(
            f"| {name} | {result['mean_accuracy']:.4f} | "
            f"{result['mean_balanced_accuracy']:.4f} | {result['mean_macro_f1']:.4f} | "
            f"{result['jaccard_stability']:.4f} |"
        )
    lines.extend(["", "## Per-group results", ""])
    for name, result in results["selectors"].items():
        lines.extend([f"### {name}", ""])
        for group in result["groups"]:
            lines.append(
                f"- Held out **{group['held_out_group']}**: accuracy "
                f"{group['accuracy']:.4f}, balanced accuracy "
                f"{group['balanced_accuracy']:.4f}, macro-F1 {group['macro_f1']:.4f}; "
                f"train n={group['n_train']}, test n={group['n_test']}."
            )
        lines.append("")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Reports: {report_path} and {markdown_path}")


if __name__ == "__main__":
    main()
