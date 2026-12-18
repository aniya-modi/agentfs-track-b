"""Leak-free repeated nested CV and biomarker subset stability metrics."""

from __future__ import annotations

from itertools import combinations
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .agent_state import AgentState
from .metadata_profiler import profile_dataset
from .schemas import AgentDebateDecision, FeatureSelectionConfig, ProbeGeneContext
from .statistics import bootstrap_mean_ci, nogueira_stability_index
from .tool_registry import FeatureSelectionToolRegistry, ToolExecutionResult


DecisionProvider = Callable[
    [AgentState], AgentDebateDecision | Mapping[str, Any]
]


class AgentRegistrySelector(BaseEstimator, TransformerMixin):
    """Fit a registry-selected feature tool and reuse its support on held-out rows.

    ``decision_provider`` receives only typed agent context (fold-local aggregate
    metadata, feature IDs, and biological records), never expression values.
    A LangGraph compiled graph can be supplied through its ``invoke`` callable.
    """

    def __init__(
        self,
        registry: FeatureSelectionToolRegistry,
        decision_provider: DecisionProvider,
        dataset_id: str,
        feature_ids: Sequence[str] | None = None,
        gene_contexts: Sequence[ProbeGeneContext] = (),
        gene_symbols: Sequence[str] | None = None,
        include_fallback_for_prediction: bool = True,
    ) -> None:
        self.registry = registry
        self.decision_provider = decision_provider
        self.dataset_id = dataset_id
        self.feature_ids = feature_ids
        self.gene_contexts = gene_contexts
        self.gene_symbols = gene_symbols
        self.include_fallback_for_prediction = include_fallback_for_prediction

    def __sklearn_clone__(self) -> AgentRegistrySelector:
        """Reuse stateless registry/provider handles when sklearn clones this step."""
        return type(self)(
            registry=self.registry,
            decision_provider=self.decision_provider,
            dataset_id=self.dataset_id,
            feature_ids=self.feature_ids,
            gene_contexts=self.gene_contexts,
            gene_symbols=self.gene_symbols,
            include_fallback_for_prediction=self.include_fallback_for_prediction,
        )

    def fit(self, X: Any, y: Any) -> AgentRegistrySelector:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError("X must be a two-dimensional sample-by-feature matrix.")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        ids = (
            [str(item) for item in self.feature_ids]
            if self.feature_ids is not None
            else [f"feature_{i}" for i in range(X_arr.shape[1])]
        )
        if len(ids) != X_arr.shape[1]:
            raise ValueError(
                f"Expected {X_arr.shape[1]} feature IDs, received {len(ids)}."
            )

        # The profiler returns aggregate-only information and sees only this fit
        # call's training partition. No expression row is included in AgentState.
        profile = profile_dataset(
            pd.DataFrame(X_arr, columns=ids),
            pd.Series(y_arr),
            dataset_id=self.dataset_id,
        )
        id_set = set(ids)
        contexts = [
            context
            for context in self.gene_contexts
            if context.probe_id in id_set
        ]
        symbols = list(self.gene_symbols) if self.gene_symbols is not None else None
        if symbols is None and contexts:
            symbol_by_probe = {
                context.probe_id: context.gene_symbol
                for context in contexts
                if context.status == "resolved" and context.gene_symbol
            }
            if all(probe_id in symbol_by_probe for probe_id in ids):
                symbols = [str(symbol_by_probe[probe_id]) for probe_id in ids]
        state: AgentState = {
            "dataset_id": self.dataset_id,
            "metadata_profile": profile,
            "probe_ids": ids,
            "gene_contexts": contexts,
            "proposed_configs": [],
        }

        response = self.decision_provider(state)
        if isinstance(response, AgentDebateDecision):
            decision = response
        elif isinstance(response, Mapping):
            candidate = response.get("final_decision", response)
            decision = AgentDebateDecision.model_validate(candidate)
        else:
            raise TypeError(
                "decision_provider must return AgentDebateDecision or a mapping "
                "containing final_decision."
            )
        if not isinstance(decision.config, FeatureSelectionConfig):
            raise TypeError("Agent decision config must be a FeatureSelectionConfig.")

        execution = self.registry.execute(
            decision.config,
            X_arr,
            y_arr,
            feature_ids=ids,
            gene_symbols=symbols,
            include_fallback_for_prediction=self.include_fallback_for_prediction,
        )
        self.decision_ = decision
        self.execution_result_ = execution
        self.metadata_profile_ = profile
        self.support_ = np.asarray(execution.selected_indices, dtype=int)
        self.n_features_in_ = X_arr.shape[1]
        self.feature_ids_in_ = np.asarray(ids, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected a 2D matrix with {self.n_features_in_} features."
            )
        return X_arr[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask


def kuncheva_stability_index(selected_sets: list[np.ndarray], n_total_features: int) -> float:
    """Compute pairwise Kuncheva Stability Index across equal-sized feature subsets.

    Returns a value in [-1, 1], where 1 indicates identical feature subsets across
    all CV splits and 0 indicates random overlap expected by chance.
    """
    m = len(selected_sets)
    if m < 2:
        return 1.0

    scores: list[float] = []
    for s_i, s_j in combinations(selected_sets, 2):
        set_i = set(map(int, s_i))
        set_j = set(map(int, s_j))
        k = len(set_i)
        if k == 0 or k >= n_total_features or len(set_j) != k:
            continue
        r = len(set_i & set_j)
        expected = (k * k) / float(n_total_features)
        denom = k - expected
        if denom > 0:
            scores.append((r - expected) / denom)

    return float(np.mean(scores)) if scores else 0.0


def jaccard_stability_index(selected_sets: list[np.ndarray]) -> float:
    """Compute mean pairwise Jaccard similarity across selected feature subsets."""
    m = len(selected_sets)
    if m < 2:
        return 1.0

    scores: list[float] = []
    for s_i, s_j in combinations(selected_sets, 2):
        set_i = set(map(int, s_i))
        set_j = set(map(int, s_j))
        union = len(set_i | set_j)
        scores.append(len(set_i & set_j) / float(union) if union > 0 else 0.0)

    return float(np.mean(scores))


def _selection_metadata(
    selector: Any, selected: np.ndarray, X_train: np.ndarray,
    pathway_incidence: Any | None = None,
) -> tuple[float, float | None]:
    """Return training-fold feature redundancy and pathway coverage, when available."""
    X_selected = np.asarray(X_train, dtype=float)[:, selected]
    if X_selected.shape[1] < 2:
        redundancy = 0.0
    else:
        corr = np.corrcoef(X_selected, rowvar=False)
        upper = np.triu_indices(X_selected.shape[1], k=1)
        redundancy = float(np.nanmean(np.nan_to_num(np.abs(corr[upper]), nan=0.0)))

    base = selector
    row_indices = selected
    if hasattr(selector, "selector_") and hasattr(selector, "candidate_indices_"):
        base = selector.selector_
        row_indices = base.get_support(indices=True)
    H = getattr(base, "H", None)
    if H is None and pathway_incidence is not None:
        H = pathway_incidence
        row_indices = selected
    if H is None and hasattr(selector, "registry"):
        H = selector.registry.H
        row_indices = selected
    if H is None:
        return redundancy, None
    if H.shape[0] != X_train.shape[1] and H.shape[0] <= int(np.max(row_indices, initial=-1)):
        return redundancy, None
    degrees = np.asarray(sparse.csr_matrix(H)[row_indices, :].sum(axis=1)).ravel()
    coverage = float(np.mean(degrees > 0)) if len(degrees) else 0.0
    return redundancy, coverage


def run_repeated_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    feature_ids: Sequence[str] | None = None,
    pathway_incidence: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a feature selector + LogisticRegression inside leakage-safe nested CV."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be a two-dimensional sample-by-feature matrix.")
    if len(y_arr) != X_arr.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")
    if feature_ids is not None and len(feature_ids) != X_arr.shape[1]:
        raise ValueError(
            f"Expected {X_arr.shape[1]} feature IDs, received {len(feature_ids)}."
        )

    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )

    accs, bal_accs, f1s = [], [], []
    selected_indices: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []

    evaluation_started = perf_counter()
    for fold_number, (train_idx, test_idx) in enumerate(
        outer_cv.split(X_arr, y_arr), start=1
    ):
        fold_started = perf_counter()
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("selector", clone(selector_factory())),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=random_state
                    ),
                ),
            ]
        )

        inner_cv = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state
        )
        if param_grid and all(len(values) == 1 for values in param_grid.values()):
            # With singleton grids there is no tuning decision to validate in
            # inner CV. Fit the fixed pipeline once per outer training fold.
            best_params = {key: values[0] for key, values in param_grid.items()}
            best_pipe = pipe.set_params(**best_params).fit(X_train, y_train)
        else:
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="balanced_accuracy",
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = search.best_params_
        y_pred = best_pipe.predict(X_test)

        accs.append(accuracy_score(y_test, y_pred))
        bal_accs.append(balanced_accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred, average="macro"))
        selector = best_pipe.named_steps["selector"]
        selected = np.asarray(selector.get_support(indices=True), dtype=int)
        selected_indices.append(selected)
        X_imputed_train = best_pipe.named_steps["imputer"].transform(X_train)
        redundancy, pathway_coverage = _selection_metadata(
            selector, selected, X_imputed_train, pathway_incidence
        )

        ids = (
            [str(feature_ids[int(i)]) for i in selected]
            if feature_ids is not None
            else [f"feature_{int(i)}" for i in selected]
        )
        fold_result: dict[str, Any] = {
            "fold": fold_number,
            "repeat": (fold_number - 1) // n_splits + 1,
            "fold_in_repeat": (fold_number - 1) % n_splits + 1,
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "accuracy": float(accs[-1]),
            "balanced_accuracy": float(bal_accs[-1]),
            "macro_f1": float(f1s[-1]),
            "elapsed_seconds": float(perf_counter() - fold_started),
            "selected_feature_redundancy": redundancy,
            "selected_pathway_coverage": pathway_coverage,
            "best_params": best_params,
            "selected_indices": selected.tolist(),
            "selected_feature_ids": ids,
        }
        decision = getattr(selector, "decision_", None)
        if decision is not None:
            fold_result["agent_decision"] = decision.model_dump(mode="json")
        execution = getattr(selector, "execution_result_", None)
        if execution is not None:
            def map_ids(indices: Sequence[int]) -> list[str]:
                return (
                    [str(feature_ids[int(i)]) for i in indices]
                    if feature_ids is not None
                    else [f"feature_{int(i)}" for i in indices]
                )

            fold_result["stage1_candidate_indices"] = execution.stage1_candidate_indices
            fold_result["stage1_candidate_count"] = len(
                execution.stage1_candidate_indices
            )
            fold_result["stage1_candidate_feature_ids"] = map_ids(
                execution.stage1_candidate_indices
            )
            fold_result["knockoff_rejected_indices"] = execution.knockoff_rejected_indices
            fold_result["knockoff_rejected_feature_ids"] = map_ids(
                execution.knockoff_rejected_indices
            )
            fold_result["fallback_feature_indices"] = execution.fallback_feature_indices
            fold_result["fallback_feature_ids"] = map_ids(
                execution.fallback_feature_indices
            )
            fold_result["knockoff_rejection_count"] = len(
                execution.knockoff_rejected_indices
            )
            fold_result["fallback_feature_count"] = len(execution.fallback_feature_indices)
            selected_set = set(selected.tolist())
            selected_fallback = sorted(
                selected_set.intersection(execution.fallback_feature_indices)
            )
            selected_rejected = sorted(
                selected_set.intersection(execution.knockoff_rejected_indices)
            )
            fold_result["selected_fallback_indices"] = selected_fallback
            fold_result["selected_fallback_feature_ids"] = map_ids(selected_fallback)
            fold_result["selected_knockoff_rejected_indices"] = selected_rejected
            fold_result["selected_knockoff_rejected_feature_ids"] = map_ids(
                selected_rejected
            )
        fold_metrics.append(fold_result)

    eligible_ksi_pairs = sum(
        1
        for set_a, set_b in combinations(selected_indices, 2)
        if 0 < len(set_a) < X_arr.shape[1] and len(set_a) == len(set_b)
    )
    return {
        "total_elapsed_seconds": float(perf_counter() - evaluation_started),
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "accuracy_bootstrap_ci": list(bootstrap_mean_ci(accs)),
        "mean_balanced_accuracy": float(np.mean(bal_accs)),
        "std_balanced_accuracy": float(np.std(bal_accs)),
        "balanced_accuracy_bootstrap_ci": list(bootstrap_mean_ci(bal_accs)),
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s)),
        "macro_f1_bootstrap_ci": list(bootstrap_mean_ci(f1s)),
        "jaccard_stability": jaccard_stability_index(selected_indices),
        "nogueira_stability": nogueira_stability_index(selected_indices, X_arr.shape[1]),
        "mean_selected_feature_redundancy": float(np.mean([
            fold["selected_feature_redundancy"] for fold in fold_metrics
        ])),
        "mean_selected_pathway_coverage": (
            float(np.mean([fold["selected_pathway_coverage"] for fold in fold_metrics
                           if fold["selected_pathway_coverage"] is not None]))
            if any(fold["selected_pathway_coverage"] is not None for fold in fold_metrics)
            else None
        ),
        "kuncheva_stability": kuncheva_stability_index(
            selected_indices, n_total_features=X_arr.shape[1]
        ),
        "kuncheva_comparable_pairs": eligible_ksi_pairs,
        "selected_indices": selected_indices,
        "fold_metrics": fold_metrics,
    }


def run_agent_repeated_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    registry: FeatureSelectionToolRegistry,
    decision_provider: DecisionProvider,
    dataset_id: str,
    feature_ids: Sequence[str] | None = None,
    gene_contexts: Sequence[ProbeGeneContext] = (),
    gene_symbols: Sequence[str] | None = None,
    classifier_c_values: Sequence[float] = (0.1, 1.0, 10.0),
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    include_fallback_for_prediction: bool = True,
) -> dict[str, Any]:
    """Evaluate an agent-configured registry selector in repeated nested CV.

    The provider is invoked during each estimator fit, including inner-CV fits,
    using only that fit's aggregate metadata and biological IDs. This allows a
    LangGraph graph's ``invoke`` method to be injected without exposing samples
    or expression values. Knockoff fallback features can be used for prediction
    but remain separately logged in each outer-fold record.
    """
    ids = list(feature_ids) if feature_ids is not None else None

    def selector_factory() -> AgentRegistrySelector:
        return AgentRegistrySelector(
            registry=registry,
            decision_provider=decision_provider,
            dataset_id=dataset_id,
            feature_ids=ids,
            gene_contexts=gene_contexts,
            gene_symbols=gene_symbols,
            include_fallback_for_prediction=include_fallback_for_prediction,
        )

    return run_repeated_nested_cv(
        X=np.asarray(X),
        y=np.asarray(y),
        selector_factory=selector_factory,
        param_grid={"classifier__C": list(classifier_c_values)},
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        feature_ids=ids,
        pathway_incidence=registry.H,
    )

def run_leave_one_group_out_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    inner_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Test transfer to each held-out group with all fitting kept in the other groups.

    For a site-transfer check, each unique site is used once as the test set.
    Hyperparameter selection uses stratified folds from the remaining sites
    only. The score is a mean across held-out groups, not a repeated-CV
    estimate; with two sites it consists of exactly two directional tests.
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    group_arr = np.asarray(groups)
    if X_arr.ndim != 2:
        raise ValueError("X must be a two-dimensional samples-by-features matrix.")
    if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
        raise ValueError("y must be one-dimensional and match the rows of X.")
    if group_arr.ndim != 1 or len(group_arr) != X_arr.shape[0]:
        raise ValueError("groups must be one-dimensional and match the rows of X.")
    if _missing_group_mask(group_arr).any():
        raise ValueError("groups cannot contain missing values.")
    if inner_splits < 2:
        raise ValueError("inner_splits must be at least 2.")
    unique_groups = np.unique(group_arr)
    if len(unique_groups) < 2:
        raise ValueError("Leave-one-group-out evaluation requires at least two groups.")

    classes = np.unique(y_arr)
    group_results: list[dict[str, Any]] = []
    selected_indices: list[np.ndarray] = []
    for held_out_group in unique_groups:
        train_idx = np.flatnonzero(group_arr != held_out_group)
        test_idx = np.flatnonzero(group_arr == held_out_group)
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]
        train_counts = {str(label): int(np.sum(y_train == label)) for label in classes}
        test_counts = {str(label): int(np.sum(y_test == label)) for label in classes}
        if min(train_counts.values()) < inner_splits:
            raise ValueError(
                f"Training groups for held-out group {held_out_group!r} do not have "
                f"{inner_splits} samples in every class: {train_counts}."
            )
        if min(test_counts.values()) == 0:
            raise ValueError(
                f"Held-out group {held_out_group!r} lacks at least one target class: {test_counts}."
            )

        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("selector", clone(selector_factory())),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=random_state
                    ),
                ),
            ]
        )
        inner_cv = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state
        )
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=inner_cv,
            scoring="balanced_accuracy",
            n_jobs=1,
            refit=True,
        ).fit(X_arr[train_idx], y_train)
        predictions = search.best_estimator_.predict(X_arr[test_idx])
        selected = search.best_estimator_.named_steps["selector"].get_support(indices=True)
        selected_indices.append(selected)
        group_results.append(
            {
                "held_out_group": str(held_out_group),
                "train_groups": [str(item) for item in unique_groups if item != held_out_group],
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "train_class_counts": train_counts,
                "test_class_counts": test_counts,
                "accuracy": float(accuracy_score(y_test, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
                "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
                "best_params": dict(search.best_params_),
                "selected_indices": [int(index) for index in selected],
            }
        )

    return {
        "evaluation": "leave_one_group_out_nested_cv",
        "group_count": len(unique_groups),
        "inner_splits": int(inner_splits),
        "n_features": int(X_arr.shape[1]),
        "mean_accuracy": float(np.mean([item["accuracy"] for item in group_results])),
        "mean_balanced_accuracy": float(
            np.mean([item["balanced_accuracy"] for item in group_results])
        ),
        "mean_macro_f1": float(np.mean([item["macro_f1"] for item in group_results])),
        "jaccard_stability": jaccard_stability_index(selected_indices),
        "groups": group_results,
    }


def _missing_group_mask(values: np.ndarray) -> np.ndarray:
    """Return a missing-value mask without imposing a pandas dependency here."""
    def is_missing(value: Any) -> bool:
        if value is None or (isinstance(value, str) and not value.strip()):
            return True
        try:
            return bool(np.isnan(value))
        except (TypeError, ValueError):
            return False

    return np.asarray([is_missing(value) for value in values], dtype=bool)
