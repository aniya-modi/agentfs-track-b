"""Pathway coverage-greedy feature selection."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from .hypergraph_experiments import _rank_scores, compute_relevance


@lru_cache(maxsize=128)
def _pathway_weights_cached(
    H_data: bytes,
    H_indices: bytes,
    H_indptr: bytes,
    H_shape: tuple[int, int],
    weighting: str,
) -> np.ndarray:
    H_csr = sparse.csr_matrix(
        (
            np.frombuffer(H_data, dtype=float),
            np.frombuffer(H_indices, dtype=np.int32),
            np.frombuffer(H_indptr, dtype=np.int32),
        ),
        shape=H_shape,
    )
    sizes = np.asarray(H_csr.sum(axis=0)).ravel()
    weights = np.zeros(H_csr.shape[1], dtype=float)
    valid = sizes > 0
    if weighting == "sqrt":
        weights[valid] = 1.0 / np.sqrt(sizes[valid])
    elif weighting == "inverse":
        weights[valid] = 1.0 / sizes[valid]
    else:
        weights[valid] = 1.0
    return weights


def _validate_inputs(
    relevance: np.ndarray,
    H: Any,
    k: int,
    lambda_c: float,
    weighting: str,
    coverage_normalization: str,
) -> tuple[np.ndarray, sparse.csr_matrix, int, float, str, str]:
    relevance_array = np.asarray(relevance, dtype=float).reshape(-1)
    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    if len(H_csr.shape) != 2:
        raise ValueError("H must be a two-dimensional incidence matrix.")
    if not np.all(np.isfinite(H_csr.data)) or np.any(H_csr.data < 0):
        raise ValueError("Invalid pathway membership")
    H_csr.data[:] = 1.0

    if H_csr.shape[0] != relevance_array.shape[0]:
        raise ValueError(
            f"H has {H_csr.shape[0]} rows for {relevance_array.shape[0]} relevance scores."
        )

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    k_int = int(k)
    if not 1 <= k_int <= H_csr.shape[0]:
        raise ValueError("Invalid k")

    lambda_c_float = float(lambda_c)
    if not np.isfinite(lambda_c_float) or lambda_c_float < 0:
        raise ValueError("Invalid coverage coefficient")
    if not np.all(np.isfinite(relevance_array)) or np.any(relevance_array < 0):
        raise ValueError("Relevance must be finite and non-negative")
    if weighting not in {"sqrt", "inverse", "uniform"}:
        raise ValueError("Unknown weighting scheme")
    if coverage_normalization not in {"none", "max_initial"}:
        raise ValueError("Unknown coverage normalization")

    return (
        relevance_array,
        H_csr,
        k_int,
        lambda_c_float,
        weighting,
        coverage_normalization,
    )


def coverage_greedy(
    relevance: np.ndarray,
    H: Any,
    k: int,
    lambda_c: float = 0.5,
    weighting: str = "sqrt",
    coverage_normalization: str = "none",
) -> dict[str, Any]:
    """Select genes by greedy marginal gain from relevance and pathway coverage.

    The objective is

        F(S) = sum(relevance[g] for g in S)
               + lambda_c * sum(w[e] for covered pathways e),

    with ``w[e]`` selected by ``weighting``. The default ``sqrt`` scheme uses
    ``1 / sqrt(|e|)``; ``inverse`` uses ``1 / |e|`` and ``uniform`` uses 1.
    At each step, the marginal gain is relevance plus the reward for pathways
    the gene would newly cover.
    """
    (
        relevance_array,
        H_csr,
        k_int,
        lambda_c_float,
        weighting,
        coverage_normalization,
    ) = _validate_inputs(
        relevance,
        H,
        k,
        lambda_c,
        weighting,
        coverage_normalization,
    )
    n_features = relevance_array.shape[0]
    n_pathways = H_csr.shape[1]

    pathway_weights = _pathway_weights_cached(
        H_csr.data.tobytes(),
        H_csr.indices.tobytes(),
        H_csr.indptr.tobytes(),
        H_csr.shape,
        weighting,
    )

    selected_mask = np.zeros(n_features, dtype=bool)
    covered = np.zeros(n_pathways, dtype=bool)
    selected: list[int] = []
    history: list[dict[str, Any]] = []
    initial_gain = np.asarray(H_csr @ pathway_weights).ravel()
    normalization_scale = 1.0
    if coverage_normalization == "max_initial":
        maximum = float(np.max(initial_gain))
        normalization_scale = 1.0 / maximum if maximum > 0 else 1.0

    for step in range(k_int):
        remaining = ~selected_mask
        relevance_only_winner = int(
            np.flatnonzero(remaining)[np.argmax(relevance_array[remaining])]
        )
        remaining_weights = pathway_weights * (~covered)
        raw_coverage_gain = np.asarray(H_csr @ remaining_weights).ravel()
        coverage_gain = normalization_scale * raw_coverage_gain
        gains = relevance_array + lambda_c_float * coverage_gain
        gains[selected_mask] = -np.inf
        best = int(np.argmax(gains))

        start = H_csr.indptr[best]
        end = H_csr.indptr[best + 1]
        pathways = H_csr.indices[start:end]
        new_pathways = pathways[~covered[pathways]]

        history.append(
            {
                "step": step + 1,
                "gene_index": best,
                "relevance": float(relevance_array[best]),
                "raw_coverage_gain": float(raw_coverage_gain[best]),
                "coverage_gain": float(coverage_gain[best]),
                "normalized_coverage_gain": float(coverage_gain[best]),
                "normalization_scale": normalization_scale,
                "marginal_gain": float(gains[best]),
                "relevance_only_winner": relevance_only_winner,
                "coverage_changed_winner": bool(best != relevance_only_winner),
                "relevance_rank": int(
                    np.sum(relevance_array > relevance_array[best])
                    + np.sum(
                        (relevance_array == relevance_array[best]) & (np.arange(n_features) < best)
                    )
                    + 1
                ),
                "new_pathways": new_pathways.tolist(),
                "has_pathway_evidence": bool(pathways.size),
            }
        )

        selected.append(best)
        selected_mask[best] = True
        covered[pathways] = True

    selected_indices = np.asarray(selected, dtype=int)
    covered_pathways = np.flatnonzero(covered)
    raw_coverage = float(pathway_weights[covered].sum())
    normalized_coverage = normalization_scale * raw_coverage
    return {
        "selected_indices": selected_indices,
        "covered_pathways": covered_pathways,
        "n_covered": int(covered.sum()),
        "weighted_coverage": raw_coverage,
        "normalization_scale": normalization_scale,
        "objective": float(
            relevance_array[selected_indices].sum() + lambda_c_float * normalized_coverage
        ),
        "raw_objective": float(
            relevance_array[selected_indices].sum() + lambda_c_float * raw_coverage
        ),
        "history": history,
    }


class CoverageGreedySelector(BaseEstimator, TransformerMixin):
    """Sklearn-compatible coverage-greedy selector.

    ``relevance_mode='gene'`` uses normalized fold-local ANOVA F-score ranks.
    ``relevance_mode='propagated'`` uses the existing hypergraph-propagated
    relevance scores from ``hypergraph_experiments``.
    """

    def __init__(
        self,
        H: Any,
        top_k: int = 50,
        lambda_c: float = 0.5,
        relevance_mode: str = "gene",
        weighting: str = "sqrt",
        coverage_normalization: str = "none",
    ):
        self.H = H
        self.top_k = top_k
        self.lambda_c = lambda_c
        self.relevance_mode = relevance_mode
        self.weighting = weighting
        self.coverage_normalization = coverage_normalization

    def fit(self, X: Any, y: Any) -> CoverageGreedySelector:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y)
        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional samples-by-features matrix.")
        if y_array.ndim != 1 or len(y_array) != X_array.shape[0]:
            raise ValueError("y must be one-dimensional and match the rows of X.")
        if self.relevance_mode not in {"gene", "propagated"}:
            raise ValueError("relevance_mode must be either 'gene' or 'propagated'.")

        if self.relevance_mode == "gene":
            relevance = compute_relevance(X_array, y_array)
        else:
            _, relevance = _rank_scores(X_array, y_array, self.H)

        result = coverage_greedy(
            relevance,
            self.H,
            self.top_k,
            lambda_c=self.lambda_c,
            weighting=self.weighting,
            coverage_normalization=self.coverage_normalization,
        )
        selection_order = result["selected_indices"]
        self.selection_order_ = selection_order
        self.history_ = result["history"]
        self.support_ = np.sort(selection_order)
        self.scores_ = relevance
        self.n_features_in_ = X_array.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_array = np.asarray(X)
        if X_array.ndim != 2 or X_array.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features seen during fit.")
        return X_array[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask


class PropagatedTopKSelector(BaseEstimator, TransformerMixin):
    """Matched top-k baseline for M5 lambda-zero relevance."""

    def __init__(self, H: Any, top_k: int = 50):
        self.H = H
        self.top_k = top_k

    def fit(self, X: Any, y: Any) -> PropagatedTopKSelector:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y)
        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional samples-by-features matrix.")
        if y_array.ndim != 1 or len(y_array) != X_array.shape[0]:
            raise ValueError("y must be one-dimensional and match the rows of X.")
        _, relevance = _rank_scores(X_array, y_array, self.H)
        k = min(int(self.top_k), X_array.shape[1])
        self.scores_ = relevance
        self.support_ = np.sort(np.argsort(-relevance, kind="mergesort")[:k])
        self.n_features_in_ = X_array.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_array = np.asarray(X)
        if X_array.ndim != 2 or X_array.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features seen during fit.")
        return X_array[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, bool)
        mask[self.support_] = True
        return mask
