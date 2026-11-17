"""Run a 15-split exploratory CV comparison with a fixed registry decision.

This is a plumbing proxy until the LangGraph decision workflow is available.
The same-data variance screen is exploratory and does not establish end-to-end
FDR control.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.cascade_filter import TwoStageKnockoffFilter
from agentfs.evaluation import run_agent_repeated_nested_cv, run_repeated_nested_cv
from agentfs.schemas import AgentDebateDecision, FeatureSelectionConfig
from agentfs.tool_registry import FeatureSelectionToolRegistry


def fixed_mrmr_decision(_state: dict) -> AgentDebateDecision:
    """Temporary deterministic choice; replace with Aniya's graph.invoke."""
    return AgentDebateDecision(
        config=FeatureSelectionConfig(
            method="mrmr",
            k=50,
            two_stage_cascade=True,
            knockoff_fdr=0.10,
        ),
        biological_rationale=(
            "Temporary fixed mRMR configuration used to exercise the CV wrapper "
            "before the LangGraph decision workflow is available."
        ),
        confidence=0.5,
    )


def load_dataset(dataset: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(PROJECT_ROOT / "data" / "processed" / f"{dataset}_processed.csv")
    target = frame.pop("target")
    if dataset == "golub":
        labels = (target.astype(str) == "AML").astype(int).to_numpy()
    else:
        labels = (target.astype(int) == 1).astype(int).to_numpy()
    return frame.to_numpy(dtype=float), labels, [str(column) for column in frame.columns]


def evaluate_dataset(dataset: str) -> dict[str, dict]:
    X, y, feature_ids = load_dataset(dataset)
    print(f"Starting {dataset}: {X.shape[0]} samples x {X.shape[1]} features", flush=True)
    common = {
        "n_splits": 5,
        "n_repeats": 3,
        "inner_splits": 3,
        "random_state": 42,
        "feature_ids": feature_ids,
    }
    registry = FeatureSelectionToolRegistry(
        cascade_filter_factory=lambda fdr: TwoStageKnockoffFilter(
            fdr=fdr,
            stage1_k=250,
            min_features=40,
        )
    )
    results = {}
    print("  Running registry fixed-config proxy", flush=True)
    results["registry_fixed_config_proxy"] = run_agent_repeated_nested_cv(
        X,
        y,
        registry=registry,
        decision_provider=fixed_mrmr_decision,
        dataset_id=dataset,
        feature_ids=feature_ids,
        classifier_c_values=(1.0,),
        include_fallback_for_prediction=True,
        **{key: value for key, value in common.items() if key != "feature_ids"},
    )
    print("  Running static F-score", flush=True)
    results["static_f_score"] = run_repeated_nested_cv(
        X,
        y,
        lambda: SelectKBest(score_func=f_classif, k=50),
        {"selector__k": [50], "classifier__C": [1.0]},
        **common,
    )
    print("  Running static mRMR", flush=True)
    results["static_mrmr"] = run_repeated_nested_cv(
        X,
        y,
        lambda: MRMRSelector(top_k=50),
        {"selector__top_k": [50], "classifier__C": [1.0]},
        **common,
    )
    print("  Running static LASSO", flush=True)
    results["static_lasso"] = run_repeated_nested_cv(
        X,
        y,
        lambda: LassoSelector(top_k=50, C=1.0),
        {
            "selector__top_k": [50],
            "selector__C": [1.0],
            "classifier__C": [1.0],
        },
        **common,
    )
    return results


def summary_only(result: dict) -> dict:
    keys = (
        "mean_accuracy",
        "std_accuracy",
        "mean_balanced_accuracy",
        "std_balanced_accuracy",
        "mean_macro_f1",
        "std_macro_f1",
        "jaccard_stability",
        "kuncheva_stability",
        "kuncheva_comparable_pairs",
        "fold_metrics",
    )
    return {key: result[key] for key in keys}


def main() -> None:
    report = {
        "status": "exploratory_fixed_config_proxy_not_langgraph_agent",
        "outer_cv": {"folds": 5, "repeats": 3, "total_splits": 15},
        "inner_splits": 3,
        "random_state": 42,
        "classifier_c": 1.0,
        "nominal_knockoff_target": 0.10,
        "screening": (
            "same-data top variance, stage1_k=250; end-to-end FDR is not established"
        ),
        "proxy_decision": {
            "method": "mrmr",
            "k": 50,
            "two_stage_cascade": True,
            "fallback_for_prediction": True,
        },
        "datasets": {},
    }
    for dataset in ("golub", "colon"):
        results = evaluate_dataset(dataset)
        report["datasets"][dataset] = {
            name: summary_only(result) for name, result in results.items()
        }
        for name, result in results.items():
            print(
                dataset,
                name,
                "BA:",
                f"{result['mean_balanced_accuracy']:.4f} +/- "
                f"{result['std_balanced_accuracy']:.4f}",
                "Macro F1:",
                f"{result['mean_macro_f1']:.4f} +/- {result['std_macro_f1']:.4f}",
                "Kuncheva:",
                f"{result['kuncheva_stability']:.4f}",
                "comparable pairs:",
                result["kuncheva_comparable_pairs"],
                flush=True,
            )
            for fold in result["fold_metrics"]:
                print(
                    "  split",
                    f"{fold['repeat']}.{fold['fold_in_repeat']}",
                    "BA",
                    f"{fold['balanced_accuracy']:.4f}",
                    "MacroF1",
                    f"{fold['macro_f1']:.4f}",
                    "selected",
                    len(fold["selected_indices"]),
                    "raw Knockoff",
                    fold.get("knockoff_rejection_count", 0),
                    "fallback",
                    fold.get("fallback_feature_count", 0),
                    flush=True,
                )

    output_path = PROJECT_ROOT / "data" / "results" / "bhumika_15_split_cv_exploratory.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved report:", output_path)


if __name__ == "__main__":
    main()
