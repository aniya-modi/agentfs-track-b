"""Repeated nested-CV evaluation and feature-selection stability metrics."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def kuncheva_stability_index(
    selected_sets: list[np.ndarray], n_total_features: int
) -> float:
    """Mean pairwise Kuncheva index for equal-size selected feature sets."""
    if n_total_features < 1:
        raise ValueError("n_total_features must be positive.")
    scores: list[float] = []
    for first, second in combinations(selected_sets, 2):
        first_set = set(map(int, first))
        second_set = set(map(int, second))
        k = len(first_set)
        if k == 0 or k >= n_total_features or len(second_set) != k:
            continue
        expected_overlap = k * k / float(n_total_features)
        denominator = k - expected_overlap
        if denominator > 0:
            observed_overlap = len(first_set & second_set)
            scores.append((observed_overlap - expected_overlap) / denominator)
    return float(np.mean(scores)) if scores else 0.0


def jaccard_stability_index(selected_sets: list[np.ndarray]) -> float:
    """Mean pairwise Jaccard similarity of the selected feature sets."""
    scores: list[float] = []
    for first, second in combinations(selected_sets, 2):
        first_set = set(map(int, first))
        second_set = set(map(int, second))
        union = first_set | second_set
        scores.append(len(first_set & second_set) / len(union) if union else 0.0)
    return float(np.mean(scores)) if scores else 1.0


def run_repeated_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate a selector and logistic model with all fitting inside CV folds."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be a two-dimensional samples-by-features matrix.")
    if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
        raise ValueError("y must be one-dimensional and match the rows of X.")
    if n_splits < 2 or inner_splits < 2 or n_repeats < 1:
        raise ValueError("Use at least two folds and one outer repeat.")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    accuracies: list[float] = []
    balanced_accuracies: list[float] = []
    macro_f1s: list[float] = []
    selected_indices: list[np.ndarray] = []
    best_params_by_fold: list[dict[str, Any]] = []

    for train_idx, test_idx in outer_cv.split(X_arr, y_arr):
        X_train, X_test = X_arr[train_idx], X_arr[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]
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
        ).fit(X_train, y_train)

        best_pipeline = search.best_estimator_
        predictions = best_pipeline.predict(X_test)
        accuracies.append(accuracy_score(y_test, predictions))
        balanced_accuracies.append(balanced_accuracy_score(y_test, predictions))
        macro_f1s.append(f1_score(y_test, predictions, average="macro"))
        selected_indices.append(
            best_pipeline.named_steps["selector"].get_support(indices=True)
        )
        best_params_by_fold.append(dict(search.best_params_))

    return {
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_balanced_accuracy": float(np.mean(balanced_accuracies)),
        "std_balanced_accuracy": float(np.std(balanced_accuracies)),
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "jaccard_stability": jaccard_stability_index(selected_indices),
        "selected_indices": selected_indices,
        "best_params_by_fold": best_params_by_fold,
    }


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
