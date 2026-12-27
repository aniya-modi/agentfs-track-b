"""Repeated nested-CV evaluation and feature-selection stability metrics."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .agent_state import AgentState
from .metadata_profiler import profile_dataset
from .schemas import AgentDebateDecision, FeatureSelectionConfig, ProbeGeneContext
from .statistics import bootstrap_mean_ci
from .tool_registry import FeatureSelectionToolRegistry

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


EXPERIMENT_SCHEMA_VERSION = "phase3-v1"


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


def probe_annotation_audit(
    probe_ids: list[str],
    indices: list[int] | np.ndarray,
    probe_to_gene: Any,
    gene_to_pathways: Any | None = None,
    *,
    include_ambiguous: bool = True,
) -> dict[str, Any]:
    """Audit probe and distinct-gene annotation coverage for one selected panel."""
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= len(probe_ids)):
        raise ValueError("Selected feature indices are outside the probe universe.")

    mapped_symbols: set[str] = set()
    annotated_probe_count = 0
    unannotated_probe_count = 0
    ambiguous_probe_count = 0
    mapped_probe_gene_pair_count = 0
    for index in selected:
        symbols = {
            str(symbol).strip().upper()
            for symbol in probe_to_gene.get(probe_ids[int(index)], [])
            if str(symbol).strip()
        }
        if not symbols:
            unannotated_probe_count += 1
            continue
        annotated_probe_count += 1
        if len(symbols) > 1:
            ambiguous_probe_count += 1
        if include_ambiguous or len(symbols) == 1:
            mapped_symbols.update(symbols)
        mapped_probe_gene_pair_count += len(symbols)

    annotated_genes = (
        mapped_symbols & set(gene_to_pathways) if gene_to_pathways is not None else set()
    )
    return {
        "selected_probe_count": int(selected.size),
        "selected_annotated_probe_count": annotated_probe_count,
        "selected_unannotated_probe_count": unannotated_probe_count,
        "unique_mapped_gene_symbols": len(mapped_symbols),
        "multiple_gene_probe_count": ambiguous_probe_count,
        "unmapped_probe_count": unannotated_probe_count,
        "duplicate_probe_gene_count": (mapped_probe_gene_pair_count - len(mapped_symbols)),
        "unique_mapped_annotated_genes": len(annotated_genes),
        "gene_level_available": gene_to_pathways is not None,
    }


def gene_level_pathway_metrics(
    probe_ids: list[str],
    indices: list[int] | np.ndarray,
    probe_to_gene: Any,
    gene_to_pathways: Any | None,
    *,
    include_ambiguous: bool = True,
) -> dict[str, Any]:
    """Return distinct-gene C1/C2/C3 using exact gene-to-pathway records."""
    if gene_to_pathways is None:
        return {
            "available": False,
            "reason": "Exact gene-to-pathway mapping resource is unavailable.",
            "c1": None,
            "c2": None,
            "c3": None,
        }
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= len(probe_ids)):
        raise ValueError("Selected feature indices are outside the probe universe.")

    genes: set[str] = set()
    for index in selected:
        symbols = {
            str(symbol).strip().upper()
            for symbol in probe_to_gene.get(probe_ids[int(index)], [])
            if str(symbol).strip()
        }
        if not include_ambiguous and len(symbols) != 1:
            continue
        genes.update(symbols)

    available_pathways = {
        pathway
        for probe in probe_ids
        for symbol in probe_to_gene.get(probe, [])
        for pathway in gene_to_pathways.get(str(symbol).strip().upper(), set())
    }
    available_count = len(available_pathways)
    if available_count == 0:
        return {
            "available": True,
            "c1": 0.0,
            "c2": 0.0,
            "c3": 0.0,
            "unique_genes": len(genes),
            "available_pathways": 0,
        }

    counts = {pathway: 0 for pathway in available_pathways}
    for gene in genes:
        for pathway in gene_to_pathways.get(gene, set()):
            counts[pathway] += 1
    values = np.asarray(list(counts.values()), dtype=int)
    return {
        "available": True,
        "c1": float(np.count_nonzero(values >= 1) / available_count),
        "c2": float(np.count_nonzero(values >= 2) / available_count),
        "c3": float(np.count_nonzero(values >= 3) / available_count),
        "unique_genes": len(genes),
        "available_pathways": available_count,
    }


def pathway_universe_audit(H: Any) -> dict[str, int]:
    """Report total, non-empty available, and empty pathway columns."""
    from scipy import sparse

    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    sizes = np.asarray(H_csr.sum(axis=0)).ravel()
    return {
        "total_pathway_columns": int(H_csr.shape[1]),
        "non_empty_available_pathways": int(np.count_nonzero(sizes > 0)),
        "empty_pathways": int(np.count_nonzero(sizes == 0)),
    }


def top_pathway_concentration(
    H: Any,
    indices: list[int] | np.ndarray,
) -> tuple[float, float]:
    """Return top-one and top-five selected-gene pathway concentration."""
    from scipy import sparse

    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    selected = np.asarray(indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= H_csr.shape[0]):
        raise ValueError("Selected feature indices are outside the incidence matrix.")
    degrees = np.asarray(H_csr[selected].sum(axis=1)).ravel()
    order = np.argsort(-degrees, kind="stable")
    total = max(
        int(np.count_nonzero(np.asarray(H_csr[selected].sum(axis=0)).ravel())),
        1,
    )
    top1 = np.asarray(H_csr[selected[order[:1]]].sum(axis=0)).ravel() > 0
    top5 = np.asarray(H_csr[selected[order[:5]]].sum(axis=0)).ravel() > 0
    return float(top1.sum() / total), float(top5.sum() / total)


def paired_fold_differences(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    *,
    metric: str = "fold_balanced_accuracy",
) -> dict[str, Any]:
    """Return paired outer-fold differences for two matched runs."""
    baseline_values = np.asarray(baseline[metric], dtype=float)
    comparison_values = np.asarray(comparison[metric], dtype=float)
    if baseline_values.shape != comparison_values.shape:
        raise ValueError("Matched runs must have the same fold shapes.")
    differences = comparison_values - baseline_values
    return {
        "mean_difference": float(differences.mean()),
        "std_difference": float(differences.std()),
        "fold_differences": differences.tolist(),
    }


def lambda_frequency_table(
    results: dict[str, Any],
) -> dict[float, int]:
    """Count selected lambda values across outer folds."""
    counts: dict[float, int] = {}
    for params in results["best_params_by_fold"]:
        value = float(params.get("selector__lambda_c", 0.0))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _save_checkpoint(
    checkpoint_path: Path,
    completed: dict[int, dict[str, Any]],
    fingerprint: str,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(
            {
                "schema_version": EXPERIMENT_SCHEMA_VERSION,
                "fingerprint": fingerprint,
                "fold_results": completed,
            },
            handle,
        )
    temporary.replace(checkpoint_path)


def _run_outer_fold(
    fold_index: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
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
        selector = best_pipeline.named_steps["selector"]
        selected_order = getattr(selector, "selection_order_", selected)
        relevance_scores = getattr(selector, "scores_", np.zeros(X_train.shape[1]))
        diagnostic_selector = selector
        while hasattr(diagnostic_selector, "selector_"):
            diagnostic_selector = diagnostic_selector.selector_
        selector_diagnostics: dict[str, Any] = {}
        for attribute in (
            "converged_",
            "n_iter_",
            "nonzero_coefficient_count_",
            "zero_coefficient_count_",
        ):
            if hasattr(diagnostic_selector, attribute):
                value = getattr(diagnostic_selector, attribute)
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                elif isinstance(value, np.generic):
                    value = value.item()
                selector_diagnostics[attribute.removesuffix("_")] = value
        imputed_train = best_pipeline.named_steps["imputer"].transform(X_train)
        return {
            "fold_index": fold_index,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "selected_indices": selected,
            "selected_feature_ordering": np.asarray(selected_order, dtype=int),
            "feature_relevance_scores": np.asarray(relevance_scores, dtype=float),
            "selector_history": list(getattr(selector, "history_", [])),
            "best_params": dict(search.best_params_),
            "inner_cv_balanced_accuracy": float(search.best_score_),
            "outer_train_indices": np.asarray(train_indices, dtype=int),
            "outer_test_indices": np.asarray(test_indices, dtype=int),
            "true_labels": np.asarray(y_test),
            "predicted_labels": np.asarray(predictions),
            "selector_diagnostics": selector_diagnostics,
            "mean_absolute_correlation": mean_absolute_pairwise_correlation(
                imputed_train,
                selected,
            ),
            "runtime_seconds": perf_counter() - fold_start,
        }


def build_experiment_fingerprint(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_ids: list[str] | None = None,
    feature_ids: list[str] | None,
    H: Any | None,
    param_grid: dict[str, list[Any]],
    n_splits: int,
    n_repeats: int,
    inner_splits: int,
    random_state: int,
    experiment_metadata: dict[str, Any] | None = None,
) -> str:
    """Return a deterministic fingerprint for a nested-CV experiment."""
    X_array = np.asarray(X)
    y_array = np.asarray(y)
    metadata = dict(experiment_metadata or {})
    feature_ids = feature_ids or [str(index) for index in range(X_array.shape[1])]
    H_array = sparse.csr_matrix(H, dtype=float) if H is not None else None
    if H_array is not None:
        H_array.sum_duplicates()
        H_array.eliminate_zeros()
        H_array.data[:] = 1.0

    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    outer_assignments = [
        [train_idx.tolist(), test_idx.tolist()]
        for train_idx, test_idx in outer_cv.split(X_array, y_array)
    ]
    inner_assignments: list[list[list[list[int]]]] = []
    for train_idx, _ in outer_cv.split(X_array, y_array):
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state,
        )
        inner_assignments.append(
            [
                [inner_train.tolist(), inner_val.tolist()]
                for inner_train, inner_val in inner_cv.split(
                    X_array[train_idx],
                    y_array[train_idx],
                )
            ]
        )

    payload = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "dataset_id": metadata.get("dataset_id", "inline"),
        "dataset_content_sha256": hashlib.sha256(X_array.tobytes()).hexdigest(),
        "label_content_sha256": hashlib.sha256(y_array.tobytes()).hexdigest(),
        "label_order": [str(item) for item in y_array.tolist()],
        "sample_ids": [str(item) for item in sample_ids] if sample_ids is not None else None,
        "feature_ids": [str(item) for item in feature_ids],
        "feature_order": [str(item) for item in feature_ids],
        "incidence_shape": list(H_array.shape) if H_array is not None else None,
        "incidence_sha256": (
            hashlib.sha256(
                H_array.data.tobytes() + H_array.indices.tobytes() + H_array.indptr.tobytes()
            ).hexdigest()
            if H_array is not None
            else None
        ),
        "annotation_snapshot": metadata.get("annotation_snapshot", "unspecified"),
        "method": metadata.get("method", "unspecified"),
        "selector_params": metadata.get("selector_params", {}),
        "param_grid": param_grid,
        "outer_splits": n_splits,
        "outer_repeats": n_repeats,
        "inner_splits": inner_splits,
        "random_seed": random_state,
        "outer_assignments": outer_assignments,
        "inner_assignments": inner_assignments,
        "classifier_config": metadata.get(
            "classifier_config",
            {
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": random_state,
            },
        ),
        "preprocessing_config": metadata.get(
            "preprocessing_config",
            {"imputer": "median", "scaler": "standard"},
        ),
        "code_version": metadata.get("code_version", EXPERIMENT_SCHEMA_VERSION),
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _checkpoint_path_for_fingerprint(
    checkpoint_path: Path,
    fingerprint: str,
) -> Path:
    candidate = checkpoint_path.with_name(
        f"{checkpoint_path.stem}.{fingerprint[:12]}{checkpoint_path.suffix}"
    )
    counter = 1
    while candidate.exists():
        candidate = checkpoint_path.with_name(
            f"{checkpoint_path.stem}.{fingerprint[:12]}.{counter}{checkpoint_path.suffix}"
        )
        counter += 1
    return candidate


def run_repeated_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    selector_factory: Callable[[], Any],
    param_grid: dict[str, list[Any]],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    cv_splits: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
    H: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    use_pipeline_cache: bool = True,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
    experiment_metadata: dict[str, Any] | None = None,
    feature_ids: list[str] | None = None,
    export_path: str | Path | None = None,
    probe_to_gene: Any | None = None,
    gene_to_pathways: Any | None = None,
    sample_ids: list[str] | None = None,
    parallel_backend: str = "loky",
) -> dict[str, Any]:
    """Evaluate a selector and logistic model with all fitting inside CV folds."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError("X must be a two-dimensional samples-by-features matrix.")
    if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
        raise ValueError("y must be one-dimensional and match the rows of X.")
    if sample_ids is not None:
        if len(sample_ids) != X_arr.shape[0]:
            raise ValueError("sample_ids must contain one ID per expression row.")
        if len(set(map(str, sample_ids))) != len(sample_ids):
            raise ValueError("sample_ids must be unique after any replicate aggregation.")
    if n_splits < 2 or inner_splits < 2 or n_repeats < 1:
        raise ValueError("Use at least two folds and one outer repeat.")

    # Use the selector's fixed annotation matrix for reporting when omitted.
    if H is None:
        H = getattr(selector_factory(), "H", None)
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
    if cv_splits is None:
        folds = list(outer_cv.split(X_arr, y_arr))
    else:
        folds = []
        for fold_number, (train_indices, test_indices) in enumerate(cv_splits, start=1):
            train_indices = np.asarray(train_indices, dtype=int)
            test_indices = np.asarray(test_indices, dtype=int)
            if (
                train_indices.ndim != 1
                or test_indices.ndim != 1
                or train_indices.size == 0
                or test_indices.size == 0
            ):
                raise ValueError(f"CV split {fold_number} must contain nonempty 1D index arrays.")
            if (
                np.any(train_indices < 0)
                or np.any(test_indices < 0)
                or np.any(train_indices >= len(y_arr))
                or np.any(test_indices >= len(y_arr))
            ):
                raise ValueError(f"CV split {fold_number} contains out-of-range row indices.")
            if np.intersect1d(train_indices, test_indices).size:
                raise ValueError(f"CV split {fold_number} has train/test row overlap.")
            folds.append((train_indices, test_indices))
        if not folds:
            raise ValueError("cv_splits must contain at least one split.")
    effective_metadata = dict(experiment_metadata or {})
    if cv_splits is not None:
        split_payload = json.dumps(
            [(train.tolist(), test.tolist()) for train, test in folds],
            separators=(",", ":"),
        )
        effective_metadata["cv_splits_sha256"] = hashlib.sha256(
            split_payload.encode("utf-8")
        ).hexdigest()
    fingerprint = build_experiment_fingerprint(
        X_arr,
        y_arr,
        sample_ids=sample_ids,
        feature_ids=feature_ids,
        H=H,
        param_grid=param_grid,
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        experiment_metadata=effective_metadata or None,
    )
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is not None and checkpoint.exists():
        with checkpoint.open("rb") as handle:
            existing = pickle.load(handle)
        existing_fingerprint = existing.get("fingerprint")
        if existing_fingerprint != fingerprint:
            checkpoint = _checkpoint_path_for_fingerprint(checkpoint, fingerprint)
            resume = False
        elif not resume:
            checkpoint = _checkpoint_path_for_fingerprint(checkpoint, fingerprint)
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
    parallel = Parallel(n_jobs=n_jobs, backend=parallel_backend, return_as="generator")
    jobs = [
        delayed(_run_outer_fold)(
            index,
            X_arr[train_idx],
            y_arr[train_idx],
            X_arr[test_idx],
            y_arr[test_idx],
            train_idx,
            test_idx,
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
            _save_checkpoint(checkpoint, completed, fingerprint)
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
    fold_inner_cv_balanced_accuracy = [
        float(item["inner_cv_balanced_accuracy"]) for item in fold_outputs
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

    fold_records: list[dict[str, Any]] = []
    for fold_index, item in enumerate(fold_outputs):
        selected = np.asarray(item["selected_indices"], dtype=int)
        selected_ids = (
            [feature_ids[int(index)] for index in selected]
            if feature_ids is not None
            else [str(int(index)) for index in selected]
        )
        selected_order = np.asarray(item["selected_feature_ordering"], dtype=int)
        selected_order_ids = (
            [feature_ids[int(index)] for index in selected_order]
            if feature_ids is not None
            else [str(int(index)) for index in selected_order]
        )
        fold_record = {
            "dataset": (experiment_metadata or {}).get("dataset_id", "inline"),
            "method": (experiment_metadata or {}).get("method", "unspecified"),
            "repeat_id": fold_index // n_splits,
            "fold_id": fold_index % n_splits,
            "random_seed": random_state,
            "selected_lambda": item["best_params"].get("selector__lambda_c"),
            "selected_classifier_c": item["best_params"].get("classifier__C"),
            "selected_feature_indices": selected.tolist(),
            "selected_probe_ids": selected_ids,
            "selected_feature_ordering": selected_order.tolist(),
            "selected_feature_ordering_ids": selected_order_ids,
            "feature_relevance_scores": np.asarray(
                item["feature_relevance_scores"], dtype=float
            ).tolist(),
            "inner_cv_balanced_accuracy": item["inner_cv_balanced_accuracy"],
            "outer_balanced_accuracy": item["balanced_accuracy"],
            "outer_macro_f1": item["macro_f1"],
            "outer_accuracy": item["accuracy"],
            "mean_absolute_correlation": item["mean_absolute_correlation"],
            "runtime_seconds": item["runtime_seconds"],
            "outer_train_indices": np.asarray(item["outer_train_indices"], dtype=int).tolist(),
            "outer_test_indices": np.asarray(item["outer_test_indices"], dtype=int).tolist(),
            "true_labels": np.asarray(item["true_labels"]).tolist(),
            "predicted_labels": np.asarray(item["predicted_labels"]).tolist(),
            "outer_train_sample_ids": (
                [str(sample_ids[int(index)]) for index in item["outer_train_indices"]]
                if sample_ids is not None else None
            ),
            "outer_test_sample_ids": (
                [str(sample_ids[int(index)]) for index in item["outer_test_indices"]]
                if sample_ids is not None else None
            ),
            "prediction_records": [
                {
                    "sample_id": str(sample_ids[int(index)]) if sample_ids is not None else str(int(index)),
                    "true_label": str(true_label),
                    "predicted_label": str(predicted_label),
                }
                for index, true_label, predicted_label in zip(
                    item["outer_test_indices"], item["true_labels"], item["predicted_labels"]
                )
            ],
            "selector_diagnostics": item.get("selector_diagnostics", {}),
        }
        if H is not None:
            c1, c2, c3 = pathway_hit_coverage(H, selected)
            _, _, _, unannotated = pathway_coverage_metrics(H, selected)
            top1, top5 = top_pathway_concentration(H, selected)
            lambda_c = float(item["best_params"].get("selector__lambda_c", 0.0))
            coverage_dominant = 0
            coverage_induced = 0
            for history_item in item["selector_history"]:
                relevance = float(history_item["relevance"])
                coverage_reward = lambda_c * float(
                    history_item.get(
                        "coverage_gain",
                        history_item.get("normalized_coverage_gain", 0.0),
                    )
                )
                coverage_dominant += int(coverage_reward > relevance)
                coverage_induced += int(bool(history_item.get("coverage_changed_winner", False)))
            total_steps = len(item["selector_history"])
            fold_record.update(
                {
                    "c1": c1,
                    "c2": c2,
                    "c3": c3,
                    "selected_feature_kegg_annotation_rate": 1.0 - unannotated,
                    "top_one_concentration": top1,
                    "top_five_concentration": top5,
                    "coverage_dominant_step_rate": (
                        coverage_dominant / total_steps if total_steps else 0.0
                    ),
                    "coverage_induced_selection_rate": (
                        coverage_induced / total_steps if total_steps else 0.0
                    ),
                }
            )
        if feature_ids is not None and probe_to_gene is not None:
            audit = probe_annotation_audit(
                feature_ids,
                selected,
                probe_to_gene,
                gene_to_pathways,
            )
            fold_record.update(audit)
            gene_metrics = gene_level_pathway_metrics(
                feature_ids,
                selected,
                probe_to_gene,
                gene_to_pathways,
            )
            fold_record.update(
                {
                    "gene_level_available": gene_metrics["available"],
                    "gene_c1": gene_metrics.get("c1"),
                    "gene_c2": gene_metrics.get("c2"),
                    "gene_c3": gene_metrics.get("c3"),
                    "unique_mapped_gene_count": gene_metrics.get("unique_genes"),
                }
            )
        fold_records.append(fold_record)

    if export_path is not None:
        export = Path(export_path)
        export.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        pd.DataFrame(fold_records).to_csv(export, index=False)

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
        "mean_selected_feature_kegg_annotation_rate": _mean_or_none(
            [
                record["selected_feature_kegg_annotation_rate"]
                for record in fold_records
                if "selected_feature_kegg_annotation_rate" in record
            ]
        ),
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
        "fold_inner_cv_balanced_accuracy": np.asarray(fold_inner_cv_balanced_accuracy, dtype=float),
        "fold_records": fold_records,
        "fold_metrics": fold_records,
        "accuracy_bootstrap_ci": bootstrap_mean_ci(accuracies) if len(accuracies) > 1 else None,
        "mean_selected_pathway_coverage": _mean_or_none(fold_pathway_coverage),
        "mean_selected_feature_redundancy": float(np.mean(fold_mean_absolute_correlation)),
        "selected_indices": selected_indices,
        "selector_history": selector_history,
        "best_params_by_fold": best_params_by_fold,
        "experiment_fingerprint": fingerprint,
        "checkpoint_path": str(checkpoint) if checkpoint is not None else None,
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
        H=registry.H,
    )
