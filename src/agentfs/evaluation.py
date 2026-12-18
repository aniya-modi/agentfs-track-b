"""Repeated nested-CV evaluation and feature-selection stability metrics."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from joblib import Memory, Parallel, delayed
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def kuncheva_stability_index(selected_sets: list[np.ndarray], n_total_features: int) -> float:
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


def pathway_jaccard_stability(
    selected_sets: list[np.ndarray],
    H_reference: Any,
    *,
    min_hits: int = 1,
) -> float:
    """Mean pairwise Jaccard similarity of covered pathway sets."""
    from scipy import sparse

    if isinstance(min_hits, bool) or not isinstance(min_hits, (int, np.integer)):
        raise TypeError("min_hits must be an integer.")
    if min_hits < 1:
        raise ValueError("min_hits must be positive.")

    H = sparse.csr_matrix(H_reference, dtype=float, copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    H.data[:] = 1.0
    pathway_sets: list[set[int]] = []
    for selected in selected_sets:
        indices = np.unique(np.asarray(selected, dtype=int))
        if np.any(indices < 0) or np.any(indices >= H.shape[0]):
            raise ValueError("Selected feature indices are outside the incidence matrix.")
        counts = np.asarray(H[indices].sum(axis=0)).ravel()
        pathway_sets.append(set(np.flatnonzero(counts >= min_hits).tolist()))

    scores: list[float] = []
    for first, second in combinations(pathway_sets, 2):
        union = first | second
        if union:
            scores.append(len(first & second) / len(union))
    return float(np.mean(scores)) if scores else float("nan")


def pathway_jaccard_stability_by_hits(
    selected_sets: list[np.ndarray],
    H_reference: Any,
) -> dict[int, float]:
    """Return pathway Jaccard stability for one-, two-, and three-hit pathways."""
    return {
        min_hits: pathway_jaccard_stability(
            selected_sets,
            H_reference,
            min_hits=min_hits,
        )
        for min_hits in (1, 2, 3)
    }


def pathway_nogueira_stability_by_hits(
    selected_sets: list[np.ndarray],
    H_reference: Any,
) -> dict[int, float]:
    """Return pathway Nogueira stability for one-, two-, and three-hit pathways."""
    return {
        min_hits: pathway_nogueira_stability(
            selected_sets,
            H_reference,
            min_hits=min_hits,
        )
        for min_hits in (1, 2, 3)
    }


def pathway_selection_matrix(
    selected_sets: list[np.ndarray],
    H_reference: Any,
    *,
    min_hits: int = 1,
) -> np.ndarray:
    """Build a run-by-pathway binary matrix for pathway-level stability."""
    from scipy import sparse

    if isinstance(min_hits, bool) or not isinstance(min_hits, (int, np.integer)):
        raise TypeError("min_hits must be an integer.")
    if min_hits < 1:
        raise ValueError("min_hits must be positive.")

    H = sparse.csr_matrix(H_reference, dtype=float, copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    H.data[:] = 1.0
    matrix = np.zeros((len(selected_sets), H.shape[1]), dtype=float)
    for row, selected in enumerate(selected_sets):
        indices = np.unique(np.asarray(selected, dtype=int))
        if np.any(indices < 0) or np.any(indices >= H.shape[0]):
            raise ValueError("Selected feature indices are outside the incidence matrix.")
        counts = np.asarray(H[indices].sum(axis=0)).ravel()
        matrix[row, counts >= min_hits] = 1.0
    return matrix


def nogueira_stability_index(
    selected_sets: list[np.ndarray],
    n_total_features: int,
) -> float:
    """Compute the Nogueira feature-selection stability measure."""
    if n_total_features < 1:
        raise ValueError("n_total_features must be positive.")
    if len(selected_sets) < 2:
        raise ValueError("At least two runs are required.")

    selection_matrix = np.zeros((len(selected_sets), n_total_features), dtype=float)
    for row, selected in enumerate(selected_sets):
        indices = np.asarray(selected, dtype=int)
        if np.any(indices < 0) or np.any(indices >= n_total_features):
            raise ValueError("Selected feature indices are outside the feature universe.")
        selection_matrix[row, indices] = 1.0

    mean_k = float(selection_matrix.sum(axis=1).mean())
    q = mean_k / float(n_total_features)
    denominator = q * (1.0 - q)
    if denominator <= 0:
        return float("nan")
    variance = np.var(selection_matrix, axis=0, ddof=1)
    return float(1.0 - variance.mean() / denominator)


def pathway_nogueira_stability(
    selected_sets: list[np.ndarray],
    H_reference: Any,
    *,
    min_hits: int = 1,
) -> float:
    """Chance-corrected pathway stability using the pathway selection matrix."""
    matrix = pathway_selection_matrix(
        selected_sets,
        H_reference,
        min_hits=min_hits,
    )
    if matrix.shape[0] < 2:
        raise ValueError("At least two runs are required.")
    mean_k = float(matrix.sum(axis=1).mean())
    q = mean_k / float(matrix.shape[1])
    denominator = q * (1.0 - q)
    if denominator <= 0:
        return float("nan")
    variance = np.var(matrix, axis=0, ddof=1)
    return float(1.0 - variance.mean() / denominator)


def mean_absolute_pairwise_correlation(
    X: np.ndarray,
    indices: list[int] | np.ndarray,
) -> float:
    """Return mean absolute pairwise correlation for a selected feature set."""
    selected = np.asarray(indices, dtype=int)
    if selected.size < 2:
        return 0.0
    selected_X = np.asarray(X, dtype=float)[:, selected]
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(selected_X, rowvar=False)
    if np.ndim(correlation) < 2:
        return 0.0
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    upper = correlation[np.triu_indices_from(correlation, k=1)]
    return float(np.abs(upper).mean()) if upper.size else 0.0


def pathway_coverage_metrics(
    H: Any,
    indices: list[int] | np.ndarray,
    *,
    weighting: str = "sqrt",
) -> tuple[float, float, float, float]:
    """Return unique pathway count, pathway coverage, and unannotated proportion."""
    from scipy import sparse

    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    selected = np.asarray(indices, dtype=int)
    if selected.size == 0:
        return 0.0, 0.0, 0.0
    if np.any(selected < 0) or np.any(selected >= H_csr.shape[0]):
        raise ValueError("Selected feature indices are outside the incidence matrix.")

    available = np.asarray(H_csr.sum(axis=0)).ravel() > 0
    selected_memberships = np.asarray(H_csr[selected].sum(axis=0)).ravel() > 0
    covered = available & selected_memberships
    available_count = int(available.sum())
    if available_count == 0:
        return (
            0.0,
            0.0,
            0.0,
            float(np.mean(np.asarray(H_csr[selected].sum(axis=1)).ravel() == 0)),
        )

    sizes = np.asarray(H_csr.sum(axis=0)).ravel()
    weights = np.zeros(H_csr.shape[1], dtype=float)
    if weighting == "sqrt":
        weights[available] = 1.0 / np.sqrt(sizes[available])
    elif weighting == "inverse":
        weights[available] = 1.0 / sizes[available]
    elif weighting == "uniform":
        weights[available] = 1.0
    else:
        raise ValueError("Unknown weighting scheme")

    pathway_count = float(covered.sum())
    pathway_coverage = pathway_count / available_count
    weighted_coverage = float(weights[covered].sum() / weights[available].sum())
    unannotated = float(np.mean(np.asarray(H_csr[selected].sum(axis=1)).ravel() == 0))
    return pathway_count, pathway_coverage, weighted_coverage, unannotated


def pathway_hit_coverage(
    H: Any,
    indices: list[int] | np.ndarray,
) -> tuple[float, float, float]:
    """Return single-, two-, and three-hit pathway coverage fractions."""
    from scipy import sparse

    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= H_csr.shape[0]):
        raise ValueError("Selected feature indices are outside the incidence matrix.")
    available = np.asarray(H_csr.sum(axis=0)).ravel() > 0
    available_count = int(available.sum())
    if available_count == 0:
        return 0.0, 0.0, 0.0
    counts = np.asarray(H_csr[selected].sum(axis=0)).ravel()
    return (
        float(np.count_nonzero(available & (counts >= 1)) / available_count),
        float(np.count_nonzero(available & (counts >= 2)) / available_count),
        float(np.count_nonzero(available & (counts >= 3)) / available_count),
    )


def annotation_degree_metrics(
    H: Any,
    indices: list[int] | np.ndarray,
) -> tuple[float, float, float, int, int]:
    """Return mean, max, median, >=2-hit, and >=3-hit annotation degrees."""
    from scipy import sparse

    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= H_csr.shape[0]):
        raise ValueError("Selected feature indices are outside the incidence matrix.")
    if selected.size == 0:
        return 0.0, 0.0, 0.0, 0, 0
    degrees = np.asarray(H_csr[selected].sum(axis=1)).ravel()
    return (
        float(degrees.mean()),
        float(degrees.max()),
        float(np.median(degrees)),
        int(np.count_nonzero(degrees >= 2)),
        int(np.count_nonzero(degrees >= 3)),
    )


def unique_mapped_gene_count(
    probe_ids: list[str],
    indices: list[int] | np.ndarray,
    probe_to_gene: Any,
) -> int:
    """Count distinct mapped gene symbols represented by selected probe indices."""
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= len(probe_ids)):
        raise ValueError("Selected feature indices are outside the probe universe.")
    symbols: set[str] = set()
    for index in selected:
        for symbol in probe_to_gene.get(probe_ids[int(index)], []):
            normalized = str(symbol).strip()
            if normalized:
                symbols.add(normalized.upper())
    return len(symbols)


def _save_checkpoint(
    checkpoint_path: Path,
    completed: dict[int, dict[str, Any]],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"fold_results": completed}, handle)
    temporary.replace(checkpoint_path)


def _run_outer_fold(
    fold_index: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    inner_splits: int,
    random_state: int,
    cache_dir: str | Path | None,
    use_pipeline_cache: bool,
) -> dict[str, Any]:
    fold_start = perf_counter()
    with threadpool_limits(limits=1):
        memory = (
            Memory(location=str(cache_dir), verbose=0)
            if use_pipeline_cache and cache_dir is not None
            else None
        )
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("selector", clone(selector_factory())),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ],
            memory=memory,
        )
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state,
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
        selected = best_pipeline.named_steps["selector"].get_support(indices=True)
        imputed_train = best_pipeline.named_steps["imputer"].transform(X_train)
        return {
            "fold_index": fold_index,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "selected_indices": selected,
            "selector_history": list(
                getattr(best_pipeline.named_steps["selector"], "history_", [])
            ),
            "best_params": dict(search.best_params_),
            "mean_absolute_correlation": mean_absolute_pairwise_correlation(
                imputed_train,
                selected,
            ),
            "runtime_seconds": perf_counter() - fold_start,
        }


def run_repeated_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    H: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    use_pipeline_cache: bool = True,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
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
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if resume and checkpoint_path is None:
        raise ValueError("resume=True requires checkpoint_path.")
    if H is not None:
        from scipy import sparse

        H_csr = sparse.csr_matrix(H)
        if H_csr.shape[0] != X_arr.shape[1]:
            raise ValueError("H must have one row per expression feature.")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    folds = list(outer_cv.split(X_arr, y_arr))
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    completed: dict[int, dict[str, Any]] = {}
    if resume and checkpoint is not None and checkpoint.exists():
        with checkpoint.open("rb") as handle:
            state = pickle.load(handle)
        completed = {int(index): result for index, result in state.get("fold_results", {}).items()}

    pending = [
        (index, train_idx, test_idx)
        for index, (train_idx, test_idx) in enumerate(folds)
        if index not in completed
    ]
    start = perf_counter()
    parallel = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")
    jobs = [
        delayed(_run_outer_fold)(
            index,
            X_arr[train_idx],
            y_arr[train_idx],
            X_arr[test_idx],
            y_arr[test_idx],
            selector_factory,
            param_grid,
            inner_splits,
            random_state,
            cache_dir,
            use_pipeline_cache,
        )
        for index, train_idx, test_idx in pending
    ]
    for fold_result in parallel(jobs):
        index = int(fold_result["fold_index"])
        completed[index] = fold_result
        if checkpoint is not None:
            _save_checkpoint(checkpoint, completed)
        if show_progress:
            completed_count = len(completed)
            elapsed = perf_counter() - start
            fraction = completed_count / len(folds)
            remaining = elapsed * (1.0 - fraction) / fraction if fraction else 0.0
            print(
                f"[outer CV] {completed_count}/{len(folds)} "
                f"({fraction * 100:.1f}%) elapsed={elapsed:.1f}s "
                f"ETA={remaining:.1f}s",
                flush=True,
            )

    fold_outputs = [completed[index] for index in range(len(folds))]
    accuracies = [float(item["accuracy"]) for item in fold_outputs]
    balanced_accuracies = [float(item["balanced_accuracy"]) for item in fold_outputs]
    macro_f1s = [float(item["macro_f1"]) for item in fold_outputs]
    selected_indices = [np.asarray(item["selected_indices"], dtype=int) for item in fold_outputs]
    selector_history = [list(item["selector_history"]) for item in fold_outputs]
    best_params_by_fold = [dict(item["best_params"]) for item in fold_outputs]
    fold_runtime_seconds = [float(item["runtime_seconds"]) for item in fold_outputs]
    fold_mean_absolute_correlation = [
        float(item["mean_absolute_correlation"]) for item in fold_outputs
    ]
    fold_unique_pathways: list[float] = []
    fold_pathway_coverage: list[float] = []
    fold_weighted_pathway_coverage: list[float] = []
    fold_unannotated_gene_proportion: list[float] = []
    if H is not None:
        for selected in selected_indices:
            unique_pathways, pathway_coverage, weighted_coverage, unannotated = (
                pathway_coverage_metrics(H, selected)
            )
            fold_unique_pathways.append(unique_pathways)
            fold_pathway_coverage.append(pathway_coverage)
            fold_weighted_pathway_coverage.append(weighted_coverage)
            fold_unannotated_gene_proportion.append(unannotated)

    def _mean_or_none(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    return {
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_balanced_accuracy": float(np.mean(balanced_accuracies)),
        "std_balanced_accuracy": float(np.std(balanced_accuracies)),
        "mean_macro_f1": float(np.mean(macro_f1s)),
        "std_macro_f1": float(np.std(macro_f1s)),
        "jaccard_stability": jaccard_stability_index(selected_indices),
        "kuncheva_stability": kuncheva_stability_index(
            selected_indices, n_total_features=X_arr.shape[1]
        ),
        "nogueira_stability": nogueira_stability_index(
            selected_indices, n_total_features=X_arr.shape[1]
        ),
        "mean_absolute_correlation": float(np.mean(fold_mean_absolute_correlation)),
        "mean_runtime_seconds": _mean_or_none(fold_runtime_seconds),
        "mean_unique_pathways": _mean_or_none(fold_unique_pathways),
        "mean_pathway_coverage": _mean_or_none(fold_pathway_coverage),
        "mean_weighted_pathway_coverage": _mean_or_none(fold_weighted_pathway_coverage),
        "mean_unannotated_gene_proportion": _mean_or_none(fold_unannotated_gene_proportion),
        "fold_accuracy": np.asarray(accuracies, dtype=float),
        "fold_balanced_accuracy": np.asarray(balanced_accuracies, dtype=float),
        "fold_macro_f1": np.asarray(macro_f1s, dtype=float),
        "fold_runtime_seconds": np.asarray(fold_runtime_seconds, dtype=float),
        "fold_mean_absolute_correlation": np.asarray(fold_mean_absolute_correlation, dtype=float),
        "fold_unique_pathways": np.asarray(fold_unique_pathways, dtype=float),
        "fold_pathway_coverage": np.asarray(fold_pathway_coverage, dtype=float),
        "fold_weighted_pathway_coverage": np.asarray(fold_weighted_pathway_coverage, dtype=float),
        "fold_unannotated_gene_proportion": np.asarray(
            fold_unannotated_gene_proportion, dtype=float
        ),
        "selected_indices": selected_indices,
        "selector_history": selector_history,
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
