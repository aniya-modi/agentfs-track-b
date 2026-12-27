"""Fit selectors on one GEO cohort and evaluate once on an independent cohort.

The test cohort is kept out of selector and classifier tuning. Both datasets
must use the same platform and feature IDs; labels are harmonized explicitly
through command-line positive/negative labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.dataset_input import load_expression_dataset
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.coverage_greedy import CoverageGreedySelector
from agentfs.hypergraph_centrality import HypergraphCentralitySelector
from agentfs.kegg import build_kegg_incidence
from agentfs.platform_annotations import load_registered_annotation


def _load_dataset(config_path: Path) -> tuple[dict[str, Any], Any, Any]:
    config_path = config_path.resolve()
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    expression, labels, _ = load_expression_dataset(
        base / config["expression_file"],
        sample_id_column=config.get("sample_id_column", "sample_id"),
        labels_path=base / config["labels_file"],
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
        inner_splits=2,
    )
    return config, expression, labels


def _binary_labels(labels: Any, positive: str, negative: str, dataset_id: str) -> np.ndarray:
    normalized = labels.astype(str).str.strip().str.casefold()
    positive_norm, negative_norm = positive.strip().casefold(), negative.strip().casefold()
    observed = set(normalized.unique())
    expected = {positive_norm, negative_norm}
    if observed != expected:
        raise ValueError(
            f"{dataset_id} has labels {sorted(observed)}, expected exactly {sorted(expected)}."
        )
    return (normalized == positive_norm).astype(int).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-config", required=True, type=Path)
    parser.add_argument("--test-config", required=True, type=Path)
    parser.add_argument("--train-positive-label", required=True)
    parser.add_argument("--train-negative-label", required=True)
    parser.add_argument("--test-positive-label", required=True)
    parser.add_argument("--test-negative-label", required=True)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fixed-coverage", action="store_true", help="Use k=50 and lambda=0.5 for matched M4/M6 comparisons.")
    args = parser.parse_args()
    if args.inner_splits < 2:
        parser.error("--inner-splits must be at least 2")

    train_config, train_expression, train_labels = _load_dataset(args.train_config)
    test_config, test_expression, test_labels = _load_dataset(args.test_config)
    if train_config["platform_id"].casefold() != test_config["platform_id"].casefold():
        parser.error("Train and test platform IDs must match for exact probe alignment.")

    train_y = _binary_labels(
        train_labels,
        args.train_positive_label,
        args.train_negative_label,
        train_config["dataset_id"],
    )
    test_y = _binary_labels(
        test_labels,
        args.test_positive_label,
        args.test_negative_label,
        test_config["dataset_id"],
    )
    train_features = [str(value) for value in train_expression.columns]
    test_feature_set = set(map(str, test_expression.columns))
    common_features = [feature for feature in train_features if feature in test_feature_set]
    if len(common_features) < 2:
        parser.error("Train and test datasets have fewer than two shared feature IDs.")
    X_train = train_expression.loc[:, common_features].to_numpy(dtype=float)
    X_test = test_expression.loc[:, common_features].to_numpy(dtype=float)

    _, annotation_spec, _ = load_registered_annotation(train_config["platform_id"])
    incidence, pathway_hashes = build_kegg_incidence(
        common_features,
        annotation_path=annotation_spec.path,
        probe_column=annotation_spec.probe_column,
        gene_symbol_column=annotation_spec.gene_symbol_column,
    )
    top_ks = sorted({min(50, len(common_features)), min(100, len(common_features))})
    pool = min(500, len(common_features))
    selectors = {
        "univariate_f_score": (
            lambda: SelectKBest(score_func=f_classif, k=top_ks[0]),
            {"selector__k": top_ks, "classifier__C": [0.1, 1.0, 10.0]},
        ),
        "hypergraph_centrality": (
            lambda: HypergraphCentralitySelector(H=incidence, top_k=top_ks[0]),
            {
                "selector__top_k": top_ks,
                "selector__spectral_weight": [0.2, 0.4],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "mrmr": (
            lambda: MRMRSelector(top_k=top_ks[0], candidate_pool=pool),
            {
                "selector__top_k": top_ks,
                "selector__candidate_pool": [pool],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "lasso": (
            lambda: LassoSelector(top_k=top_ks[0]),
            {
                "selector__top_k": top_ks,
                "selector__C": [0.5, 1.0],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
    }
    for variant in ("m6b", "m6c"):
        selectors[variant] = (
            lambda variant=variant: DiminishingCoverageSelector(
                H=incidence, top_k=top_ks[0], variant=variant,
                weighting="sqrt", coverage_normalization="max_initial",
            ),
            {"selector__top_k": top_ks, "selector__lambda_c": [0.0, 0.5],
             "classifier__C": [0.1, 1.0, 10.0]},
        )

    if args.fixed_coverage:
        if len(common_features) < 50:
            parser.error("At least 50 shared probes are required.")
        c_grid = {"classifier__C": [0.1, 1.0, 10.0]}
        selectors = {
            "f_score": (lambda: SelectKBest(f_classif, k=50), c_grid),
            "mrmr": (lambda: MRMRSelector(top_k=50, candidate_pool=100), c_grid),
            "lasso": (lambda: LassoSelector(top_k=50, C=1.0), c_grid),
            "m4": (lambda: CoverageGreedySelector(H=incidence, top_k=50, lambda_c=0.5,
                     relevance_mode="gene", weighting="sqrt", coverage_normalization="max_initial"), c_grid),
        }
        for variant in ("m6a", "m6b", "m6c"):
            selectors[variant] = (
                lambda variant=variant: DiminishingCoverageSelector(
                    H=incidence, top_k=50, lambda_c=0.5, variant=variant,
                    weighting="sqrt", coverage_normalization="max_initial"), c_grid)

    counts = lambda values: {
        "negative": int(np.sum(values == 0)),
        "positive": int(np.sum(values == 1)),
    }
    report: dict[str, Any] = {
        "evaluation": "external_cohort_transfer",
        "train_dataset": train_config["dataset_id"],
        "test_dataset": test_config["dataset_id"],
        "platform_id": train_config["platform_id"],
        "endpoint": "harmonized binary bone-metastasis event",
        "label_harmonization": {
            "positive": {
                train_config["dataset_id"]: args.train_positive_label,
                test_config["dataset_id"]: args.test_positive_label,
            },
            "negative": {
                train_config["dataset_id"]: args.train_negative_label,
                test_config["dataset_id"]: args.test_negative_label,
            },
        },
        "train_samples": len(train_y),
        "test_samples": len(test_y),
        "train_class_counts": counts(train_y),
        "test_class_counts": counts(test_y),
        "train_features": int(train_expression.shape[1]),
        "test_features": int(test_expression.shape[1]),
        "shared_features": len(common_features),
        "pathway_incidence_shape": list(incidence.shape),
        "pathway_memberships": int(incidence.nnz),
        "pathway_snapshot_sha256": pathway_hashes,
        "protocol": {
            "fixed_coverage": args.fixed_coverage,
            "inner_splits": args.inner_splits,
            "inner_selection_metric": "balanced_accuracy",
            "outer_test_cohort_used_for_tuning": False,
            "imputation_selection_scaling_and_classifier_fit_on_training_cohort_only": True,
            "classifier": "class-weighted logistic regression",
            "preprocessing_notes": {
                train_config["dataset_id"]: train_config["preprocessing"]["performed_by_source"],
                test_config["dataset_id"]: test_config["preprocessing"]["performed_by_source"],
            },
        },
        "selectors": {},
    }
    inner_cv = StratifiedKFold(
        n_splits=args.inner_splits, shuffle=True, random_state=args.seed
    )
    for name, (selector_factory, grid) in selectors.items():
        print(f"Tuning {name} on {train_config['dataset_id']} and evaluating on {test_config['dataset_id']}...")
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("selector", selector_factory()),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=args.seed
                    ),
                ),
            ]
        )
        search = GridSearchCV(
            pipeline,
            grid,
            cv=inner_cv,
            scoring="balanced_accuracy",
            n_jobs=1,
            refit=True,
        ).fit(X_train, train_y)
        predictions = search.best_estimator_.predict(X_test)
        fitted_selector = search.best_estimator_.named_steps["selector"]
        selected_ids = [common_features[index] for index in fitted_selector.get_support(indices=True)]
        report["selectors"][name] = {
            "accuracy": float(accuracy_score(test_y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, predictions)),
            "macro_f1": float(f1_score(test_y, predictions, average="macro", zero_division=0)),
            "training_inner_cv_balanced_accuracy": float(search.best_score_),
            "best_params": search.best_params_,
            "selected_feature_count": len(selected_ids),
            "selected_feature_ids": selected_ids,
        }

    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = report_path.with_suffix(".md")
    lines = [
        f"# External cohort transfer: {report['train_dataset']} → {report['test_dataset']}",
        "",
        f"**Platform:** {report['platform_id']}  ",
        f"**Endpoint:** {report['endpoint']}  ",
        (
            f"**Samples:** train {report['train_samples']} "
            f"(negative {report['train_class_counts']['negative']}, "
            f"positive {report['train_class_counts']['positive']}), "
            f"test {report['test_samples']} "
            f"(negative {report['test_class_counts']['negative']}, "
            f"positive {report['test_class_counts']['positive']})  "
        ),
        f"**Shared probes:** {report['shared_features']}  ",
        f"**Pathway memberships:** {report['pathway_memberships']}",
        "",
        "Hyperparameters were selected by stratified inner CV on the training cohort only. The external test cohort was evaluated once and was not used for feature selection, scaling, or model tuning.",
        "",
        "| Selector | Accuracy | Balanced accuracy | Macro-F1 | Train inner-CV balanced accuracy | Features |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in report["selectors"].items():
        lines.append(
            f"| {name} | {result['accuracy']:.4f} | {result['balanced_accuracy']:.4f} | "
            f"{result['macro_f1']:.4f} | {result['training_inner_cv_balanced_accuracy']:.4f} | "
            f"{result['selected_feature_count']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "This is a directional transfer experiment on two public cohorts. The small positive class in the external cohort and differences in source processing limit precision. Harmonized labels represent a related bone-metastasis event endpoint; they do not guarantee identical follow-up or ascertainment definitions. This is not clinical validation.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Reports: {report_path} and {markdown_path}")


if __name__ == "__main__":
    main()
