"""Degree-aware diminishing-return pathway coverage selectors."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from .hypergraph_experiments import compute_relevance

M6Variant = Literal["m6a", "m6b", "m6c"]
CoverageNormalization = Literal["none", "max_initial"]


def _validate_inputs(
    relevance: np.ndarray,
    H: Any,
    k: int,
    lambda_c: float,
    variant: str,
    weighting: str,
    coverage_normalization: str,
) -> tuple[np.ndarray, sparse.csr_matrix, int, float]:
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
    if not np.all(np.isfinite(relevance_array)) or np.any(relevance_array < 0):
        raise ValueError("Relevance must be finite and non-negative")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    k_int = int(k)
    if not 1 <= k_int <= H_csr.shape[0]:
        raise ValueError("Invalid k")
    lambda_c_float = float(lambda_c)
    if not np.isfinite(lambda_c_float) or lambda_c_float < 0:
        raise ValueError("Invalid coverage coefficient")
    if variant not in {"m6a", "m6b", "m6c"}:
        raise ValueError("Unknown M6 variant")
    if weighting not in {"sqrt", "inverse", "uniform"}:
        raise ValueError("Unknown weighting scheme")
    if coverage_normalization not in {"none", "max_initial"}:
        raise ValueError("Unknown coverage normalization")
    return relevance_array, H_csr, k_int, lambda_c_float


@lru_cache(maxsize=128)
def _pathway_weights_cached(
    H_data: bytes,
    H_indices: bytes,
    H_indptr: bytes,
    H_shape: tuple[int, int],
    weighting: str,
) -> np.ndarray:
    H = sparse.csr_matrix(
        (
            np.frombuffer(H_data, dtype=float),
            np.frombuffer(H_indices, dtype=np.int32),
            np.frombuffer(H_indptr, dtype=np.int32),
        ),
        shape=H_shape,
    )
    sizes = np.asarray(H.sum(axis=0)).ravel()
    weights = np.zeros(H.shape[1], dtype=float)
    valid = sizes > 0
    if weighting == "sqrt":
        weights[valid] = 1.0 / np.sqrt(sizes[valid])
    elif weighting == "inverse":
        weights[valid] = 1.0 / sizes[valid]
    else:
        weights[valid] = 1.0
    return weights


def _coverage_score(
    contributions: np.ndarray,
    weights: np.ndarray,
    variant: str,
) -> np.ndarray:
    if variant == "m6a":
        return np.log1p(contributions) * weights
    if variant == "m6b":
        return np.minimum(1.0, contributions) * weights
    return np.log1p(contributions) * weights


def _coverage_gain(
    H: sparse.csr_matrix,
    contributions: np.ndarray,
    weights: np.ndarray,
    feature_contributions: np.ndarray,
    variant: str,
) -> np.ndarray:
    # Evaluate marginal rewards only on nonzero memberships.
    col = H.indices
    mass = np.repeat(feature_contributions, np.diff(H.indptr))
    updated = _coverage_score(contributions[col] + mass, weights[col], variant)
    delta = updated - _coverage_score(contributions, weights, variant)[col]
    return np.asarray(
        sparse.csr_matrix((delta * H.data, H.indices, H.indptr), shape=H.shape).sum(axis=1)
    ).ravel()


def diminishing_coverage_greedy(
    relevance: np.ndarray,
    H: Any,
    k: int,
    lambda_c: float = 0.5,
    variant: M6Variant = "m6c",
    weighting: str = "sqrt",
    coverage_normalization: CoverageNormalization = "none",
) -> dict[str, Any]:
    """Greedy M6 selector with diminishing pathway coverage."""
    relevance_array, H_csr, k_int, lambda_c_float = _validate_inputs(
        relevance,
        H,
        k,
        lambda_c,
        variant,
        weighting,
        coverage_normalization,
    )
    n_features = relevance_array.shape[0]
    n_pathways = H_csr.shape[1]
    weights = _pathway_weights_cached(
        H_csr.data.tobytes(),
        H_csr.indices.tobytes(),
        H_csr.indptr.tobytes(),
        H_csr.shape,
        weighting,
    )
    degrees = np.asarray(H_csr.sum(axis=1)).ravel()
    feature_contributions = np.ones(n_features, dtype=float)
    if variant in {"m6b", "m6c"}:
        feature_contributions = 1.0 / np.sqrt(np.maximum(1.0, degrees))

    contributions = np.zeros(n_pathways, dtype=float)
    selected_mask = np.zeros(n_features, dtype=bool)
    selected: list[int] = []
    history: list[dict[str, Any]] = []

    initial_gain = _coverage_gain(
        H_csr,
        contributions,
        weights,
        feature_contributions,
        variant,
    )
    normalization_scale = 1.0
    if coverage_normalization == "max_initial":
        maximum = float(np.max(initial_gain))
        normalization_scale = 1.0 / maximum if maximum > 0 else 1.0

    for step in range(k_int):
        remaining = ~selected_mask
        relevance_only_winner = int(
            np.flatnonzero(remaining)[np.argmax(relevance_array[remaining])]
        )
        raw_gain = _coverage_gain(
            H_csr,
            contributions,
            weights,
            feature_contributions,
            variant,
        )
        normalized_gain = normalization_scale * raw_gain
        gains = relevance_array + lambda_c_float * normalized_gain
        gains[selected_mask] = -np.inf
        best = int(np.argmax(gains))
        pathways = H_csr.indices[H_csr.indptr[best] : H_csr.indptr[best + 1]]
        new_pathways = pathways[contributions[pathways] == 0]
        history.append(
            {
                "step": step + 1,
                "gene_index": best,
                "relevance": float(relevance_array[best]),
                "raw_coverage_gain": float(raw_gain[best]),
                "normalized_coverage_gain": float(normalized_gain[best]),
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
        contributions[pathways] += feature_contributions[best]

    selected_indices = np.asarray(selected, dtype=int)
    raw_coverage = float(np.sum(_coverage_score(contributions, weights, variant)))
    normalized_coverage = normalization_scale * raw_coverage
    return {
        "selected_indices": selected_indices,
        "covered_pathways": np.flatnonzero(contributions > 0),
        "n_covered": int(np.count_nonzero(contributions > 0)),
        "raw_coverage": raw_coverage,
        "normalized_coverage": normalized_coverage,
        "normalization_scale": normalization_scale,
        "objective": float(
            relevance_array[selected_indices].sum() + lambda_c_float * normalized_coverage
        ),
        "raw_objective": float(
            relevance_array[selected_indices].sum() + lambda_c_float * raw_coverage
        ),
        "history": history,
    }


class DiminishingCoverageSelector(BaseEstimator, TransformerMixin):
    """Sklearn-compatible M6a/M6b/M6c coverage selector."""

    def __init__(
        self,
        H: Any,
        top_k: int = 50,
        lambda_c: float = 0.5,
        variant: M6Variant = "m6c",
        weighting: str = "sqrt",
        coverage_normalization: CoverageNormalization = "none",
    ):
        self.H = H
        self.top_k = top_k
        self.lambda_c = lambda_c
        self.variant = variant
        self.weighting = weighting
        self.coverage_normalization = coverage_normalization

    def fit(self, X: Any, y: Any) -> DiminishingCoverageSelector:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y)
        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional samples-by-features matrix.")
        if y_array.ndim != 1 or len(y_array) != X_array.shape[0]:
            raise ValueError("y must be one-dimensional and match the rows of X.")
        relevance = compute_relevance(X_array, y_array)
        result = diminishing_coverage_greedy(
            relevance,
            self.H,
            self.top_k,
            lambda_c=self.lambda_c,
            variant=self.variant,
            weighting=self.weighting,
            coverage_normalization=self.coverage_normalization,
        )
        self.selection_order_ = result["selected_indices"]
        self.history_ = result["history"]
        self.raw_scores_ = result
        self.scores_ = relevance
        self.support_ = np.sort(self.selection_order_)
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
