"""Unified Tool Registry exposing validated feature-selection tools to LLM agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectKBest, f_classif

from .baseline_selectors import LassoSelector, MRMRSelector
from .hypergraph_centrality import HypergraphCentralitySelector
from .schemas import FeatureSelectionConfig


@dataclass(frozen=True)
class ToolSpec:
    """Metadata describing a registered feature-selection tool for LLM agents."""

    name: str
    description: str
    requires_hypergraph: bool
    default_params: dict[str, Any]


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured output returned after running a validated selector on training data."""

    method: str
    k_requested: int
    k_selected: int
    two_stage_cascade_applied: bool
    knockoff_fdr: float
    selected_indices: list[int]
    selected_feature_ids: list[str]
    X_train_selected: np.ndarray
    stage1_candidate_indices: list[int]
    knockoff_rejected_indices: list[int]
    fallback_feature_indices: list[int]


class FeatureSelectionToolRegistry:
    """Registry mapping Pydantic ``FeatureSelectionConfig`` objects to estimators.

    Supports pluggable integration with Bhumika's exploratory same-data variance
    screen + Knockoff filter without claiming end-to-end FDR control.
    """

    def __init__(
        self,
        H: Any | None = None,
        cascade_filter_factory: Callable[[float], BaseEstimator] | None = None,
    ):
        self.H = H
        self.cascade_filter_factory = cascade_filter_factory
        self._specs: dict[str, ToolSpec] = {
            "hypergraph_centrality": ToolSpec(
                name="hypergraph_centrality",
                description=(
                    "Ranks genes by combining fold-local ANOVA F-scores with spectral "
                    "random-walk centrality over the KEGG pathway hypergraph."
                ),
                requires_hypergraph=True,
                default_params={"spectral_weight": 0.4, "damping": 0.85},
            ),
            "mrmr": ToolSpec(
                name="mrmr",
                description=(
                    "Minimum Redundancy Maximum Relevance (mRMR) greedy selector balancing "
                    "class separation against pairwise feature correlation."
                ),
                requires_hypergraph=False,
                default_params={"candidate_pool": 500},
            ),
            "lasso": ToolSpec(
                name="lasso",
                description=(
                    "L1-regularized logistic regression selector retaining features with "
                    "the largest sparse weight magnitudes."
                ),
                requires_hypergraph=False,
                default_params={"C": 1.0},
            ),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        """Return JSON-serializable tool definitions for LangGraph Planner/Judge prompts."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "requires_hypergraph": spec.requires_hypergraph,
                "available": (self.H is not None) if spec.requires_hypergraph else True,
                "default_params": spec.default_params,
            }
            for spec in self._specs.values()
        ]

    def build_selector(
        self,
        config: FeatureSelectionConfig,
        feature_indices: Sequence[int] | None = None,
    ) -> BaseEstimator:
        """Instantiate the requested selector from a validated ``FeatureSelectionConfig``."""
        if config.method == "hypergraph_centrality":
            if self.H is None:
                raise ValueError(
                    "Method 'hypergraph_centrality' requires pathway incidence matrix H."
                )
            H = self.H
            if feature_indices is not None:
                H = H[np.asarray(feature_indices, dtype=int), :]
            return HypergraphCentralitySelector(H=H, top_k=config.k)
        if config.method == "mrmr":
            return MRMRSelector(top_k=config.k)
        if config.method == "lasso":
            return LassoSelector(top_k=config.k)
        raise ValueError(f"Unsupported selection method: {config.method}")

    def execute(
        self,
        config: FeatureSelectionConfig,
        X_train: Any,
        y_train: Any,
        feature_ids: Sequence[str] | None = None,
        include_fallback_for_prediction: bool = True,
    ) -> ToolExecutionResult:
        """Fit a validated selector on training data and return selected columns.

        For the exploratory Knockoff cascade, fallback candidates can be included
        for prediction while remaining separately reported from raw rejections.
        """
        X_arr = np.asarray(X_train, dtype=float)
        y_arr = np.asarray(y_train)
        n_features = X_arr.shape[1]

        if feature_ids is not None and len(feature_ids) != n_features:
            raise ValueError(
                f"Expected {n_features} feature_ids, received {len(feature_ids)}."
            )

        cascade_applied = False
        stage1_candidate_indices: list[int] = []
        knockoff_rejected_indices: list[int] = []
        fallback_feature_indices: list[int] = []
        candidate_indices = np.arange(n_features, dtype=int)

        # Optional cascade fit is kept separate so non-FDR fallback candidates can
        # be explicitly included for prediction without relabeling them as rejections.
        if config.two_stage_cascade and n_features > config.k:
            if self.cascade_filter_factory is not None:
                cascade = clone(self.cascade_filter_factory(config.knockoff_fdr))
                cascade.fit(X_arr, y_arr)
                stage1_candidate_indices = [
                    int(i)
                    for i in getattr(cascade, "stage1_support_", np.empty(0, dtype=int))
                ]
                raw_support = np.asarray(cascade.get_support(indices=True), dtype=int)
                fallback_support = np.asarray(
                    getattr(cascade, "fallback_support_", np.empty(0, dtype=int)),
                    dtype=int,
                )
                knockoff_rejected_indices = [int(i) for i in raw_support]
                fallback_feature_indices = [int(i) for i in fallback_support]
                candidate_indices = raw_support
                if include_fallback_for_prediction:
                    candidate_indices = np.union1d(candidate_indices, fallback_support)
                cascade_applied = True
            elif config.method != "hypergraph_centrality":
                # Keep full dimension when H is indexed over all original features
                pre_k = min(n_features, max(config.k * 4, 250))
                cascade = SelectKBest(score_func=f_classif, k=pre_k).fit(X_arr, y_arr)
                candidate_indices = cascade.get_support(indices=True)
                cascade_applied = True

        if candidate_indices.size == 0:
            raise ValueError(
                "The cascade produced no Knockoff rejections. Enable "
                "include_fallback_for_prediction to use the separately tracked "
                "exploratory fallback candidates."
            )

        X_candidates = X_arr[:, candidate_indices]
        selector = self.build_selector(config, feature_indices=candidate_indices)
        selector.fit(X_candidates, y_arr)
        X_selected = selector.transform(X_candidates)

        # Map final selected indices back to original feature space
        selector_support = selector.get_support(indices=True)
        final_indices = candidate_indices[selector_support]

        final_indices_list = [int(i) for i in final_indices]
        selected_ids = (
            [str(feature_ids[i]) for i in final_indices_list]
            if feature_ids is not None
            else [f"feature_{i}" for i in final_indices_list]
        )

        return ToolExecutionResult(
            method=config.method,
            k_requested=config.k,
            k_selected=len(final_indices_list),
            two_stage_cascade_applied=cascade_applied,
            knockoff_fdr=config.knockoff_fdr,
            selected_indices=final_indices_list,
            selected_feature_ids=selected_ids,
            X_train_selected=X_selected,
            stage1_candidate_indices=stage1_candidate_indices,
            knockoff_rejected_indices=knockoff_rejected_indices,
            fallback_feature_indices=fallback_feature_indices,
        )
