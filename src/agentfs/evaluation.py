"""Leak-free repeated nested CV and biomarker subset stability metrics."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Callable

import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
    """Evaluate a feature selector + LogisticRegression inside leakage-safe nested CV."""
    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )

    accs, bal_accs, f1s = [], [], []
    selected_indices: list[np.ndarray] = []

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = Pipeline(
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
            pipe,
            param_grid=param_grid,
            cv=inner_cv,
            scoring="balanced_accuracy",
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        y_pred = best_pipe.predict(X_test)

        accs.append(accuracy_score(y_test, y_pred))
        bal_accs.append(balanced_accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred, average="macro"))
        selected_indices.append(best_pipe.named_steps["selector"].get_support(indices=True))

    return {
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_balanced_accuracy": float(np.mean(bal_accs)),
        "std_balanced_accuracy": float(np.std(bal_accs)),
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s)),
        "jaccard_stability": jaccard_stability_index(selected_indices),
        "selected_indices": selected_indices,
    }
