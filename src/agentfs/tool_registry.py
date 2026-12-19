"""Unified Tool Registry exposing validated feature-selection tools to LLM agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectKBest, f_classif

from .baseline_selectors import (
    ElasticNetSelector, GeneSymbolLLMSelector, LassoSelector, MRMRSelector,
    PairwiseGraphSelector, PathwayGroupLassoSelector, RandomForestImportanceSelector, ReliefFSelector,
    SVMRFESelector,
)
from .hypergraph_centrality import HypergraphPropagationSelector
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
        llm_symbol_scorer: Callable[[Sequence[str]], Sequence[float]] | None = None,
    ):
        self.H = H
        self.cascade_filter_factory = cascade_filter_factory
        self.llm_symbol_scorer = llm_symbol_scorer
        self._specs: dict[str, ToolSpec] = {
            "hypergraph_centrality": ToolSpec(
                name="hypergraph_centrality",
                description=(
                    "Ranks genes by blending fold-local ANOVA relevance with its "
                    "iteratively propagated scores over the normalized KEGG pathway "
                    "hypergraph operator. This is a propagation heuristic, not an "
                    "eigenvector or spectral-centrality method."
                ),
                requires_hypergraph=True,
                default_params={"propagation_weight": 0.4, "damping": 0.85},
            ),
            "pairwise_graph": ToolSpec(
                name="pairwise_graph",
                description="Ranks features using fold-local relevance propagated over gene co-membership adjacency H H^T.",
                requires_hypergraph=True,
                default_params={"graph_weight": 0.4},
            ),
            "pathway_group_lasso": ToolSpec(
                name="pathway_group_lasso",
                description="Fits multinomial logistic regression with overlapping KEGG pathway group penalties.",
                requires_hypergraph=True,
                default_params={"group_penalty": 0.05},
            ),
            "mrmr": ToolSpec(
                name="mrmr",
                description=(
                    "MI-prefiltered mRMR-MID: shortlist candidates by training-fold "
                    "mutual information, then greedily balance feature-class MI "
                    "against mean pairwise feature MI."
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
            "relief_f": ToolSpec("relief_f", "Ranks features by multiclass ReliefF nearest-hit/nearest-miss score.", False, {"n_neighbors": 10}),
            "svm_rfe": ToolSpec("svm_rfe", "Linear SVM recursive feature elimination within the training fold.", False, {"C": 1.0, "step": 0.2}),
            "elastic_net": ToolSpec("elastic_net", "Ranks features by elastic-net logistic coefficient magnitude.", False, {"C": 1.0, "l1_ratio": 0.5}),
            "random_forest": ToolSpec("random_forest", "Ranks features by training-fold random-forest impurity importance.", False, {"n_estimators": 300}),
            "llm_select": ToolSpec("llm_select", "Scores gene symbols only with an injected single-agent scorer; expression and labels are not sent.", False, {"provider": "injected"}),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        """Return JSON-serializable tool definitions for LangGraph Planner/Judge prompts."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "requires_hypergraph": spec.requires_hypergraph,
                "available": ((self.H is not None) if spec.requires_hypergraph else True)
                and (self.llm_symbol_scorer is not None if name == "llm_select" else True),
                "default_params": spec.default_params,
            }
            for name, spec in self._specs.items()
        ]

    def build_selector(
        self,
        config: FeatureSelectionConfig,
        feature_indices: Sequence[int] | None = None,
        gene_symbols: Sequence[str] | None = None,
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
            return HypergraphPropagationSelector(H=H, top_k=config.k)
        if config.method == "pairwise_graph":
            if self.H is None:
                raise ValueError("Method 'pairwise_graph' requires pathway incidence matrix H.")
            H = self.H if feature_indices is None else self.H[np.asarray(feature_indices, dtype=int), :]
            return PairwiseGraphSelector(H=H, top_k=config.k)
        if config.method == "pathway_group_lasso":
            if self.H is None:
                raise ValueError("Method 'pathway_group_lasso' requires pathway incidence matrix H.")
            H = self.H if feature_indices is None else self.H[np.asarray(feature_indices, dtype=int), :]
            return PathwayGroupLassoSelector(H=H, top_k=config.k)
        if config.method == "mrmr":
            return MRMRSelector(top_k=config.k)
        if config.method == "lasso":
            return LassoSelector(top_k=config.k)
        if config.method == "relief_f":
            return ReliefFSelector(top_k=config.k)
        if config.method == "svm_rfe":
            return SVMRFESelector(top_k=config.k)
        if config.method == "elastic_net":
            return ElasticNetSelector(top_k=config.k)
        if config.method == "random_forest":
            return RandomForestImportanceSelector(top_k=config.k)
        if config.method == "llm_select":
            if self.llm_symbol_scorer is None:
                raise ValueError("llm_select requires an injected gene-symbol-only scorer.")
            if gene_symbols is None:
                raise ValueError("llm_select requires verified gene symbols for every feature.")
            symbols = list(gene_symbols)
            if feature_indices is not None:
                symbols = [symbols[int(i)] for i in feature_indices]
            return GeneSymbolLLMSelector(gene_symbols=symbols, scorer=self.llm_symbol_scorer, top_k=config.k)
        raise ValueError(f"Unsupported selection method: {config.method}")

    def execute(
        self,
        config: FeatureSelectionConfig,
        X_train: Any,
        y_train: Any,
        feature_ids: Sequence[str] | None = None,
        gene_symbols: Sequence[str] | None = None,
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
        if gene_symbols is not None and len(gene_symbols) != n_features:
            raise ValueError(f"Expected {n_features} gene_symbols, received {len(gene_symbols)}.")

        cascade_applied = False
        stage1_candidate_indices: list[int] = []
        knockoff_rejected_indices: list[int] = []
        fallback_feature_indices: list[int] = []
        candidate_indices = np.arange(n_features, dtype=int)

        # Optional cascade fit is kept separate so non-FDR fallback candidates can
        # be explicitly included for prediction without relabeling them as rejections.
        if config.two_stage_cascade and n_features > config.k and config.method != "llm_select":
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
        selector = self.build_selector(config, feature_indices=candidate_indices, gene_symbols=gene_symbols)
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
