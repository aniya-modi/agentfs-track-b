"""Run the M1-M5 feature-selection ablation study on the Golub benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold

from agentfs.bio_rag import load_probe_annotation
from agentfs.coverage_greedy import CoverageGreedySelector, PropagatedTopKSelector
from agentfs.diminishing_coverage import DiminishingCoverageSelector
from agentfs.evaluation import (
    annotation_degree_metrics,
    gene_level_pathway_metrics,
    pathway_hit_coverage,
    pathway_jaccard_stability_by_hits,
    pathway_nogueira_stability_by_hits,
    pathway_universe_audit,
    probe_annotation_audit,
    run_repeated_nested_cv,
    unique_mapped_gene_count,
)
from agentfs.hypergraph_centrality import HypergraphPropagationSelector
from agentfs.hypergraph_experiments import BioStatSoftRedundancySelector, _rank_scores
from agentfs.kegg import build_gene_pathway_memberships, build_kegg_incidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLUB_PATH = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
ANNOTATION_PATH = PROJECT_ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv"
CLASSIFIER_C_VALUES = [0.1, 1.0, 10.0]


@dataclass(frozen=True)
class AblationMethod:
    name: str
    selector_factory: Callable[[], Any]
    param_grid: dict[str, list[Any]]


def _checkpoint_path(
    checkpoint_dir: str | Path | None,
    experiment_name: str,
) -> Path | None:
    if checkpoint_dir is None:
        return None
    safe_name = experiment_name.replace("/", "_").replace(" ", "_")
    return Path(checkpoint_dir) / f"{safe_name}.pkl"


def randomize_incidence(H: Any, seed: int) -> sparse.csr_matrix:
    """Degree-preserving random edge swap for a binary incidence matrix."""
    H_csr = sparse.csr_matrix(H, dtype=float, copy=True)
    H_csr.sum_duplicates()
    H_csr.eliminate_zeros()
    H_csr.data[:] = 1.0
    if H_csr.shape[0] < 2 or H_csr.nnz == 0:
        return H_csr

    row_sets = [set(H_csr.getrow(index).indices.tolist()) for index in range(H_csr.shape[0])]
    nonempty_rows = np.flatnonzero(H_csr.getnnz(axis=1))
    rng = np.random.default_rng(seed)
    attempts = max(100, 10 * H_csr.nnz)

    for _ in range(attempts):
        if len(nonempty_rows) < 2:
            break
        row1, row2 = rng.choice(nonempty_rows, size=2, replace=False)
        if not row_sets[row1] or not row_sets[row2]:
            continue
        column1 = int(rng.choice(sorted(row_sets[row1])))
        column2 = int(rng.choice(sorted(row_sets[row2])))
        if column1 == column2:
            continue
        if column1 in row_sets[row2] or column2 in row_sets[row1]:
            continue

        row_sets[row1].remove(column1)
        row_sets[row1].add(column2)
        row_sets[row2].remove(column2)
        row_sets[row2].add(column1)

    rows: list[int] = []
    columns: list[int] = []
    for row_index, memberships in enumerate(row_sets):
        rows.extend([row_index] * len(memberships))
        columns.extend(sorted(memberships))
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=float), (rows, columns)),
        shape=H_csr.shape,
    )


def _ablation_methods(H: sparse.csr_matrix) -> list[AblationMethod]:
    """Define fixed M1-M5 configurations for component attribution."""
    return [
        AblationMethod(
            "M1_F-score_top-k",
            lambda: SelectKBest(score_func=f_classif, k=50),
            {
                "selector__k": [50],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        AblationMethod(
            "M2_Existing_hypergraph",
            lambda: HypergraphPropagationSelector(H=H, top_k=50, propagation_weight=0.4),
            {
                "selector__top_k": [50],
                "selector__propagation_weight": [0.4],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        AblationMethod(
            "M3_Existing_complementary",
            lambda: BioStatSoftRedundancySelector(
                H=H,
                top_k=50,
                alpha=0.5,
                gamma=0.25,
            ),
            {
                "selector__top_k": [50],
                "selector__alpha": [0.5],
                "selector__gamma": [0.25],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        AblationMethod(
            "M4_Coverage_greedy",
            lambda: CoverageGreedySelector(
                H=H,
                top_k=50,
                lambda_c=0.5,
                relevance_mode="gene",
                weighting="sqrt",
            ),
            {
                "selector__top_k": [50],
                "selector__lambda_c": [0.5],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        AblationMethod(
            "M5_Hypergraph_coverage_greedy",
            lambda: CoverageGreedySelector(
                H=H,
                top_k=50,
                lambda_c=0.5,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            {
                "selector__top_k": [50],
                "selector__lambda_c": [0.5],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
    ]


def _coverage_metrics(
    H: sparse.csr_matrix,
    selected_indices: list[np.ndarray],
) -> tuple[float, float]:
    pathway_sizes = np.asarray(H.sum(axis=0)).ravel()
    weights = np.zeros(pathway_sizes.shape[0], dtype=float)
    valid = pathway_sizes > 0
    weights[valid] = 1.0 / np.sqrt(pathway_sizes[valid])

    counts: list[int] = []
    weighted: list[float] = []
    for indices in selected_indices:
        covered = np.asarray(H[np.asarray(indices, dtype=int)].sum(axis=0)).ravel() > 0
        counts.append(int(covered.sum()))
        weighted.append(float(weights[covered].sum()))
    return float(np.mean(counts)), float(np.mean(weighted))


def random_feature_panels(
    H: sparse.csr_matrix,
    *,
    panel_size: int,
    n_runs: int,
    seed: int,
) -> list[np.ndarray]:
    """Generate uniform random feature panels with unique feature indices."""
    if panel_size < 1 or panel_size > H.shape[0]:
        raise ValueError("panel_size must be between 1 and the feature universe.")
    if n_runs < 2:
        raise ValueError("n_runs must be at least 2.")
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(H.shape[0], size=panel_size, replace=False)) for _ in range(n_runs)]


def annotation_degree_matched_panels(
    H: sparse.csr_matrix,
    reference_selected_sets: list[np.ndarray],
    *,
    seed: int,
) -> list[np.ndarray]:
    """Generate panels that preserve each reference panel's annotation-degree counts."""
    if not reference_selected_sets:
        raise ValueError("reference_selected_sets cannot be empty.")
    degrees = np.asarray(H.sum(axis=1)).ravel().astype(int)
    rng = np.random.default_rng(seed)
    panels: list[np.ndarray] = []
    for reference in reference_selected_sets:
        reference_indices = np.asarray(reference, dtype=int)
        if np.any(reference_indices < 0) or np.any(reference_indices >= H.shape[0]):
            raise ValueError("Reference feature indices are outside the feature universe.")
        target_degrees = degrees[reference_indices]
        available = {
            degree: set(np.flatnonzero(degrees == degree).tolist()) for degree in np.unique(degrees)
        }
        selected: list[int] = []
        for target_degree in target_degrees:
            candidates = available[target_degree]
            if candidates:
                index = int(rng.choice(sorted(candidates)))
                candidates.remove(index)
                selected.append(index)
            else:
                remaining = set(range(H.shape[0])) - set(selected)
                if not remaining:
                    break
                selected.append(int(rng.choice(sorted(remaining))))
        panels.append(np.sort(np.asarray(selected, dtype=int)))
    return panels


def _pathway_stability_row(
    method: str,
    selected_sets: list[np.ndarray],
    H: sparse.csr_matrix,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
) -> dict[str, Any]:
    jaccard = pathway_jaccard_stability_by_hits(selected_sets, H)
    nogueira = pathway_nogueira_stability_by_hits(selected_sets, H)
    degree_rows = [annotation_degree_metrics(H, selected) for selected in selected_sets]
    hit_rows = [pathway_hit_coverage(H, selected) for selected in selected_sets]
    mean_degrees = np.asarray([row[0] for row in degree_rows])
    max_degrees = np.asarray([row[1] for row in degree_rows])
    median_degrees = np.asarray([row[2] for row in degree_rows])
    two_hit_genes = np.asarray([row[3] for row in degree_rows])
    three_hit_genes = np.asarray([row[4] for row in degree_rows])
    c1 = np.asarray([row[0] for row in hit_rows])
    c2 = np.asarray([row[1] for row in hit_rows])
    c3 = np.asarray([row[2] for row in hit_rows])

    row: dict[str, Any] = {
        "Method": method,
        "Pathway Jaccard h=1": f"{jaccard[1]:.4f}",
        "Pathway Jaccard h=2": f"{jaccard[2]:.4f}",
        "Pathway Jaccard h=3": f"{jaccard[3]:.4f}",
        "Pathway Nogueira h=1": f"{nogueira[1]:.4f}",
        "Pathway Nogueira h=2": f"{nogueira[2]:.4f}",
        "Pathway Nogueira h=3": f"{nogueira[3]:.4f}",
        "Mean pathways/gene": f"{mean_degrees.mean():.4f}",
        "Max pathways/gene": f"{max_degrees.max():.4f}",
        "Median pathways/gene": f"{median_degrees.mean():.4f}",
        "Genes with >=2 pathways": f"{two_hit_genes.mean():.2f}",
        "Genes with >=3 pathways": f"{three_hit_genes.mean():.2f}",
        "C1 pathway coverage": f"{c1.mean():.4f}",
        "C2 pathway coverage": f"{c2.mean():.4f}",
        "C3 pathway coverage": f"{c3.mean():.4f}",
    }
    if probe_ids is not None and probe_to_gene is not None:
        unique_genes = [
            unique_mapped_gene_count(probe_ids, selected, probe_to_gene)
            for selected in selected_sets
        ]
        row["Unique mapped genes"] = f"{np.mean(unique_genes):.2f}"
    else:
        row["Unique mapped genes"] = "N/A"
    return row


def _top_concentration(
    H: sparse.csr_matrix,
    selected_sets: list[np.ndarray],
) -> tuple[float, float]:
    top1_values: list[float] = []
    top5_values: list[float] = []
    for indices in selected_sets:
        selected = np.asarray(indices, dtype=int)
        degrees = np.asarray(H[selected].sum(axis=1)).ravel()
        order = np.argsort(-degrees, kind="stable")
        total = max(
            int(np.count_nonzero(np.asarray(H[selected].sum(axis=0)).ravel())),
            1,
        )
        top1 = np.asarray(H[selected[order[:1]]].sum(axis=0)).ravel() > 0
        top5 = np.asarray(H[selected[order[:5]]].sum(axis=0)).ravel() > 0
        top1_values.append(float(top1.sum() / total))
        top5_values.append(float(top5.sum() / total))
    return float(np.mean(top1_values)), float(np.mean(top5_values))


def _coverage_dominant_step_rate(
    selector_history: list[list[dict[str, Any]]],
    lambda_c: float,
) -> float:
    coverage_dominant = 0
    total = 0
    for fold_history in selector_history:
        for item in fold_history:
            relevance = float(item["relevance"])
            coverage_reward = lambda_c * float(item["coverage_gain"])
            coverage_dominant += int(coverage_reward > relevance)
            total += 1
    return coverage_dominant / total if total else 0.0


def _m6_coverage_dominant_step_rate(
    selector_history: list[list[dict[str, Any]]],
    lambda_c: float,
) -> float:
    coverage_dominant = 0
    total = 0
    for fold_history in selector_history:
        for item in fold_history:
            relevance = float(item["relevance"])
            coverage_reward = lambda_c * float(item["normalized_coverage_gain"])
            coverage_dominant += int(coverage_reward > relevance)
            total += 1
    return coverage_dominant / total if total else 0.0


def _coverage_dominant_step_rate_from_result(
    result: dict[str, Any],
    *,
    is_m6: bool,
) -> float:
    coverage_dominant = 0
    total = 0
    for fold_history, params in zip(
        result["selector_history"],
        result["best_params_by_fold"],
    ):
        lambda_c = float(params["selector__lambda_c"])
        for item in fold_history:
            relevance = float(item["relevance"])
            coverage_reward = lambda_c * float(
                item["normalized_coverage_gain"] if is_m6 else item["coverage_gain"]
            )
            coverage_dominant += int(coverage_reward > relevance)
            total += 1
    return coverage_dominant / total if total else 0.0


def _coverage_induced_selection_rate_from_result(
    result: dict[str, Any],
) -> float:
    changed = 0
    total = 0
    for fold_history in result["selector_history"]:
        for item in fold_history:
            if "coverage_changed_winner" not in item:
                raise ValueError(
                    "Historical selector history lacks coverage_changed_winner; "
                    "rerun this experiment."
                )
            changed += int(bool(item["coverage_changed_winner"]))
            total += 1
    return changed / total if total else 0.0


def _complete_method_row(
    name: str,
    result: dict[str, Any],
    H: sparse.csr_matrix,
    *,
    is_m6: bool,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    gene_to_pathways: Any | None = None,
) -> dict[str, Any]:
    degree_rows = [
        annotation_degree_metrics(H, selected) for selected in result["selected_indices"]
    ]
    hit_rows = [pathway_hit_coverage(H, selected) for selected in result["selected_indices"]]
    top1, top5 = _top_concentration(H, result["selected_indices"])
    pathway_row = _pathway_stability_row(
        name,
        result["selected_indices"],
        H,
        probe_ids,
        probe_to_gene,
    )
    unique_genes = (
        np.mean(
            [
                unique_mapped_gene_count(probe_ids, selected, probe_to_gene)
                for selected in result["selected_indices"]
            ]
        )
        if probe_ids is not None and probe_to_gene is not None
        else None
    )
    coverage_dominant_rate = _coverage_dominant_step_rate_from_result(
        result,
        is_m6=is_m6,
    )
    coverage_induced_rate = _coverage_induced_selection_rate_from_result(result)
    annotation_rows = (
        [
            probe_annotation_audit(
                probe_ids,
                selected,
                probe_to_gene,
                gene_to_pathways,
            )
            for selected in result["selected_indices"]
        ]
        if probe_ids is not None and probe_to_gene is not None
        else []
    )
    gene_metrics = (
        [
            gene_level_pathway_metrics(
                probe_ids,
                selected,
                probe_to_gene,
                gene_to_pathways,
            )
            for selected in result["selected_indices"]
        ]
        if probe_ids is not None and probe_to_gene is not None
        else []
    )
    universe = pathway_universe_audit(H)
    return {
        "Method": name,
        "Accuracy": (f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}"),
        "Balanced accuracy": (
            f"{result['mean_balanced_accuracy']:.4f} ± {result['std_balanced_accuracy']:.4f}"
        ),
        "Macro F1": (f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}"),
        "Feature Jaccard": f"{result['jaccard_stability']:.4f}",
        "Feature Kuncheva": f"{result['kuncheva_stability']:.4f}",
        "Feature Nogueira": f"{result['nogueira_stability']:.4f}",
        "Pathway Jaccard h=1": pathway_row["Pathway Jaccard h=1"],
        "Pathway Jaccard h=2": pathway_row["Pathway Jaccard h=2"],
        "Pathway Jaccard h=3": pathway_row["Pathway Jaccard h=3"],
        "Pathway Nogueira h=1": pathway_row["Pathway Nogueira h=1"],
        "Pathway Nogueira h=2": pathway_row["Pathway Nogueira h=2"],
        "Pathway Nogueira h=3": pathway_row["Pathway Nogueira h=3"],
        "Mean abs correlation": f"{result['mean_absolute_correlation']:.4f}",
        "C1": f"{np.mean([row[0] for row in hit_rows]):.4f}",
        "C2": f"{np.mean([row[1] for row in hit_rows]):.4f}",
        "C3": f"{np.mean([row[2] for row in hit_rows]):.4f}",
        "Weighted pathway coverage": (f"{result['mean_weighted_pathway_coverage']:.4f}"),
        "Mean pathways/gene": (f"{np.mean([row[0] for row in degree_rows]):.4f}"),
        "Max pathways/gene": f"{np.max([row[1] for row in degree_rows]):.4f}",
        "Median pathways/gene": (f"{np.mean([row[2] for row in degree_rows]):.4f}"),
        "Genes >=2 pathways": f"{np.mean([row[3] for row in degree_rows]):.2f}",
        "Genes >=3 pathways": f"{np.mean([row[4] for row in degree_rows]):.2f}",
        "Top-one concentration": f"{top1:.4f}",
        "Top-five concentration": f"{top5:.4f}",
        "coverage_dominant_step_rate": f"{coverage_dominant_rate:.4f}",
        "coverage_induced_selection_rate": f"{coverage_induced_rate:.4f}",
        "Unique mapped genes": (f"{unique_genes:.2f}" if unique_genes is not None else "N/A"),
        "Unannotated proportion": (f"{result['mean_unannotated_gene_proportion']:.4f}"),
        "Selected probes": (
            f"{np.mean([row['selected_probe_count'] for row in annotation_rows]):.2f}"
            if annotation_rows
            else "N/A"
        ),
        "Selected annotated probes": (
            f"{np.mean([row['selected_annotated_probe_count'] for row in annotation_rows]):.2f}"
            if annotation_rows
            else "N/A"
        ),
        "Selected unannotated probes": (
            f"{np.mean([row['selected_unannotated_probe_count'] for row in annotation_rows]):.2f}"
            if annotation_rows
            else "N/A"
        ),
        "Multiple-gene probes": (
            f"{np.mean([row['multiple_gene_probe_count'] for row in annotation_rows]):.2f}"
            if annotation_rows
            else "N/A"
        ),
        "Duplicate probe-gene count": (
            f"{np.mean([row['duplicate_probe_gene_count'] for row in annotation_rows]):.2f}"
            if annotation_rows
            else "N/A"
        ),
        "Gene C1": (
            f"{np.mean([row['c1'] for row in gene_metrics if row['available']]):.4f}"
            if gene_metrics and all(row["available"] for row in gene_metrics)
            else "Unavailable"
        ),
        "Gene C2": (
            f"{np.mean([row['c2'] for row in gene_metrics if row['available']]):.4f}"
            if gene_metrics and all(row["available"] for row in gene_metrics)
            else "Unavailable"
        ),
        "Gene C3": (
            f"{np.mean([row['c3'] for row in gene_metrics if row['available']]):.4f}"
            if gene_metrics and all(row["available"] for row in gene_metrics)
            else "Unavailable"
        ),
        "Total pathway columns": universe["total_pathway_columns"],
        "Available pathways": universe["non_empty_available_pathways"],
        "Empty pathways": universe["empty_pathways"],
        "Runtime (s)": f"{result['mean_runtime_seconds']:.4f}",
    }


def randomization_diagnostics(
    H_reference: sparse.csr_matrix,
    H_randomized: sparse.csr_matrix,
) -> dict[str, Any]:
    """Describe whether a degree-preserving randomization changed topology."""
    original = sparse.csr_matrix(H_reference, dtype=float, copy=True)
    randomized = sparse.csr_matrix(H_randomized, dtype=float, copy=True)
    original.sum_duplicates()
    randomized.sum_duplicates()
    original.eliminate_zeros()
    randomized.eliminate_zeros()
    original.data[:] = 1.0
    randomized.data[:] = 1.0
    if original.shape != randomized.shape:
        raise ValueError("Original and randomized incidence matrices must have the same shape.")

    original_mask = original.astype(bool)
    randomized_mask = randomized.astype(bool)
    changed = original_mask != randomized_mask
    changed_memberships = int(changed.sum())
    replacement_fraction = changed_memberships / (2 * original.nnz)
    return {
        "shape": list(original.shape),
        "nnz": int(original.nnz),
        "randomized_nnz": int(randomized.nnz),
        "changed_memberships": changed_memberships,
        "raw_symmetric_difference": changed_memberships,
        "original_membership_replacement_fraction": float(replacement_fraction),
        "changed_membership_fraction": float(replacement_fraction),
        "row_degrees_preserved": bool(
            np.array_equal(
                np.asarray(original.sum(axis=1)).ravel(),
                np.asarray(randomized.sum(axis=1)).ravel(),
            )
        ),
        "pathway_degrees_preserved": bool(
            np.array_equal(
                np.asarray(original.sum(axis=0)).ravel(),
                np.asarray(randomized.sum(axis=0)).ravel(),
            )
        ),
        "topology_reused": True,
        "topology_fixed_across_folds": True,
    }


def m5_randomized_diagnostics(
    selected_sets: list[np.ndarray],
    H_reference: sparse.csr_matrix,
    H_randomized: sparse.csr_matrix,
    selector_history: list[list[dict[str, Any]]] | None = None,
    *,
    randomization_seed: int,
) -> dict[str, Any]:
    """Diagnose M5 randomized feature panels, masks, and greedy dominance."""
    if not selected_sets:
        raise ValueError("selected_sets cannot be empty.")
    feature_panels = {
        tuple(np.sort(np.asarray(indices, dtype=int)).tolist()) for indices in selected_sets
    }
    pathway_masks: set[tuple[int, ...]] = set()
    mask_rows: list[np.ndarray] = []
    for indices in selected_sets:
        mask = np.asarray(H_reference[np.asarray(indices, dtype=int)].sum(axis=0)).ravel() > 0
        mask_rows.append(mask)
        pathway_masks.add(tuple(np.flatnonzero(mask).tolist()))

    feature_intersection = set(feature_panels.pop())
    for panel in feature_panels:
        feature_intersection.intersection_update(panel)
    feature_panels.add(tuple(sorted(feature_intersection)))
    mask_intersection = np.ones(H_reference.shape[1], dtype=bool)
    mask_union = np.zeros(H_reference.shape[1], dtype=bool)
    for mask in mask_rows:
        mask_intersection &= mask
        mask_union |= mask

    coverage = np.asarray(
        [pathway_hit_coverage(H_reference, indices)[0] for indices in selected_sets]
    )
    top1_contributions: list[float] = []
    top5_contributions: list[float] = []
    for indices in selected_sets:
        degrees = np.asarray(H_reference[np.asarray(indices, dtype=int)].sum(axis=1)).ravel()
        order = np.argsort(-degrees, kind="stable")
        total = int(
            np.count_nonzero(
                np.asarray(H_reference[np.asarray(indices, dtype=int)].sum(axis=0)).ravel()
            )
        )
        total = max(total, 1)
        top1 = (
            np.asarray(H_reference[np.asarray(indices, dtype=int)[order[:1]]].sum(axis=0)).ravel()
            > 0
        )
        top5 = (
            np.asarray(H_reference[np.asarray(indices, dtype=int)[order[:5]]].sum(axis=0)).ravel()
            > 0
        )
        top1_contributions.append(float(top1.sum() / total))
        top5_contributions.append(float(top5.sum() / total))

    relevance_values: list[float] = []
    coverage_reward_values: list[float] = []
    coverage_dominant_steps = 0
    relevance_dominant_steps = 0
    if selector_history:
        for fold_history in selector_history:
            for item in fold_history:
                relevance = float(item["relevance"])
                reward = float(item["marginal_gain"]) - relevance
                relevance_values.append(relevance)
                coverage_reward_values.append(reward)
                if reward > relevance:
                    coverage_dominant_steps += 1
                elif relevance > reward:
                    relevance_dominant_steps += 1

    randomization = randomization_diagnostics(H_reference, H_randomized)
    return {
        "randomization_seed": randomization_seed,
        "unique_feature_panels": len(
            {tuple(np.sort(np.asarray(indices, dtype=int)).tolist()) for indices in selected_sets}
        ),
        "unique_pathway_masks": len(pathway_masks),
        "intersection_feature_count": len(feature_intersection),
        "pathways_covered_every_fold": int(mask_intersection.sum()),
        "pathways_never_covered": int((~mask_union).sum()),
        "mean_pathway_coverage": float(coverage.mean()),
        "min_pathway_coverage": float(coverage.min()),
        "max_pathway_coverage": float(coverage.max()),
        "mean_top1_annotation_contribution": float(np.mean(top1_contributions)),
        "mean_top5_annotation_contribution": float(np.mean(top5_contributions)),
        "mean_relevance": float(np.mean(relevance_values)) if relevance_values else None,
        "mean_coverage_reward": (
            float(np.mean(coverage_reward_values)) if coverage_reward_values else None
        ),
        "coverage_dominant_steps": coverage_dominant_steps,
        "relevance_dominant_steps": relevance_dominant_steps,
        **randomization,
    }


def _paired_difference(
    baseline: dict[str, Any],
    comparison: dict[str, Any],
    metric: str,
) -> tuple[float, float]:
    baseline_values = baseline[f"fold_{metric}"]
    comparison_values = comparison[f"fold_{metric}"]
    if len(baseline_values) != len(comparison_values):
        raise ValueError("Paired runs must have the same number of outer folds.")
    differences = comparison_values - baseline_values
    return float(np.mean(differences)), float(np.std(differences))


def run_ablation_study(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run M1-M5 and the real/random/no-hypergraph M5 comparison."""
    results: dict[str, dict[str, Any]] = {}
    for method in _ablation_methods(H):
        checkpoint_name = method.name
        if method.name == "M4_Coverage_greedy":
            checkpoint_name = "M4_Coverage_greedy_k50_lambda0.5_sqrt"
        elif method.name == "M5_Hypergraph_coverage_greedy":
            checkpoint_name = "M5_Hypergraph_coverage_greedy_k50_lambda0.5_sqrt"
        results[method.name] = run_repeated_nested_cv(
            X,
            y,
            selector_factory=method.selector_factory,
            param_grid=method.param_grid,
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            H=H,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_path=_checkpoint_path(checkpoint_dir, checkpoint_name),
            resume=resume,
            show_progress=show_progress,
        )

    randomized_H = randomize_incidence(H, seed=random_state)
    no_H = sparse.csr_matrix((H.shape[0], 0), dtype=float)
    for name, incidence in (
        ("M5_Randomized_hypergraph", randomized_H),
        ("M5_No_hypergraph", no_H),
    ):
        checkpoint_name = (
            f"M5_Randomized_hypergraph_seed{random_state}"
            if name == "M5_Randomized_hypergraph"
            else "M5_No_hypergraph"
        )
        results[name] = run_repeated_nested_cv(
            X,
            y,
            selector_factory=lambda incidence=incidence: CoverageGreedySelector(
                H=incidence,
                top_k=50,
                lambda_c=0.5,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            param_grid={
                "selector__top_k": [50],
                "selector__lambda_c": [0.5],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            H=H,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_path=_checkpoint_path(checkpoint_dir, checkpoint_name),
            resume=resume,
            show_progress=show_progress,
        )

    summary_rows: list[dict[str, Any]] = []
    for name, result in results.items():
        summary_rows.append(
            {
                "Method": name,
                "Accuracy": (f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}"),
                "Balanced accuracy": (
                    f"{result['mean_balanced_accuracy']:.4f} ± "
                    f"{result['std_balanced_accuracy']:.4f}"
                ),
                "Macro F1": (f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}"),
                "Jaccard": f"{result['jaccard_stability']:.4f}",
                "Kuncheva": f"{result['kuncheva_stability']:.4f}",
                "Nogueira": f"{result['nogueira_stability']:.4f}",
                "Mean abs correlation": f"{result['mean_absolute_correlation']:.4f}",
                "Mean covered pathways": (
                    f"{result['mean_unique_pathways']:.2f}"
                    if result["mean_unique_pathways"] is not None
                    else "N/A"
                ),
                "Mean pathway coverage": (
                    f"{result['mean_pathway_coverage']:.4f}"
                    if result["mean_pathway_coverage"] is not None
                    else "N/A"
                ),
                "Mean sqrt-weighted coverage": (
                    f"{result['mean_weighted_pathway_coverage']:.4f}"
                    if result["mean_weighted_pathway_coverage"] is not None
                    else "N/A"
                ),
                "Mean unannotated-gene proportion": (
                    f"{result['mean_unannotated_gene_proportion']:.4f}"
                    if result["mean_unannotated_gene_proportion"] is not None
                    else "N/A"
                ),
                "Mean runtime (s)": f"{result['mean_runtime_seconds']:.4f}",
            }
        )

    pairwise = [
        ("M1_vs_M2", "M1_F-score_top-k", "M2_Existing_hypergraph"),
        ("M1_vs_M4", "M1_F-score_top-k", "M4_Coverage_greedy"),
        ("M2_vs_M5", "M2_Existing_hypergraph", "M5_Hypergraph_coverage_greedy"),
        ("M3_vs_M5", "M3_Existing_complementary", "M5_Hypergraph_coverage_greedy"),
        ("M4_vs_M5", "M4_Coverage_greedy", "M5_Hypergraph_coverage_greedy"),
        (
            "M5_real_vs_random",
            "M5_Hypergraph_coverage_greedy",
            "M5_Randomized_hypergraph",
        ),
        (
            "M5_real_vs_no_hypergraph",
            "M5_Hypergraph_coverage_greedy",
            "M5_No_hypergraph",
        ),
    ]
    comparison_rows: list[dict[str, Any]] = []
    for label, baseline, comparison in pairwise:
        balanced_mean, balanced_std = _paired_difference(
            results[baseline], results[comparison], "balanced_accuracy"
        )
        macro_mean, macro_std = _paired_difference(
            results[baseline], results[comparison], "macro_f1"
        )
        comparison_rows.append(
            {
                "Comparison": label,
                "Paired balanced-accuracy difference": (
                    f"{balanced_mean:+.4f} ± {balanced_std:.4f}"
                ),
                "Paired macro-F1 difference": f"{macro_mean:+.4f} ± {macro_std:.4f}",
            }
        )

    pathway_rows: list[dict[str, Any]] = []
    for name, result in results.items():
        selected_sets = result["selected_indices"]
        pathway_rows.append(
            _pathway_stability_row(
                name,
                selected_sets,
                H,
                probe_ids,
                probe_to_gene,
            )
        )

        random_panels = random_feature_panels(
            H,
            panel_size=50,
            n_runs=len(selected_sets),
            seed=random_state,
        )
        pathway_rows.append(
            _pathway_stability_row(
                f"{name}__random_panel",
                random_panels,
                H,
                probe_ids,
                probe_to_gene,
            )
        )

        degree_matched_panels = annotation_degree_matched_panels(
            H,
            selected_sets,
            seed=random_state,
        )
        pathway_rows.append(
            _pathway_stability_row(
                f"{name}__degree_matched_panel",
                degree_matched_panels,
                H,
                probe_ids,
                probe_to_gene,
            )
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(comparison_rows),
        pd.DataFrame(pathway_rows),
    )


def run_lambda_sensitivity(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    lambda_values: list[float],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    top_k: int = 50,
    weighting: str = "sqrt",
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run M4/M5 lambda sensitivity on the same repeated nested-CV splits."""
    rows: list[dict[str, Any]] = []
    for method, relevance_mode in (
        ("M4_Coverage_greedy", "gene"),
        ("M5_Hypergraph_coverage_greedy", "propagated"),
    ):
        for lambda_c in lambda_values:
            result = run_repeated_nested_cv(
                X,
                y,
                selector_factory=lambda relevance_mode=relevance_mode, lambda_c=lambda_c: (
                    CoverageGreedySelector(
                        H=H,
                        top_k=top_k,
                        lambda_c=lambda_c,
                        relevance_mode=relevance_mode,
                        weighting=weighting,
                    )
                ),
                param_grid={
                    "selector__top_k": [top_k],
                    "selector__lambda_c": [lambda_c],
                    "classifier__C": CLASSIFIER_C_VALUES,
                },
                n_splits=n_splits,
                n_repeats=n_repeats,
                inner_splits=inner_splits,
                random_state=random_state,
                H=H,
                n_jobs=n_jobs,
                cache_dir=cache_dir,
                checkpoint_path=_checkpoint_path(
                    checkpoint_dir,
                    f"{method}_k{top_k}_lambda{lambda_c}_{weighting}",
                ),
                resume=resume,
                show_progress=show_progress,
            )
            degree_rows = [
                annotation_degree_metrics(H, selected) for selected in result["selected_indices"]
            ]
            hit_rows = [
                pathway_hit_coverage(H, selected) for selected in result["selected_indices"]
            ]
            pathway_row = _pathway_stability_row(
                method,
                result["selected_indices"],
                H,
                probe_ids,
                probe_to_gene,
            )
            top1, top5 = _top_concentration(H, result["selected_indices"])
            unique_genes = (
                np.mean(
                    [
                        unique_mapped_gene_count(
                            probe_ids,
                            selected,
                            probe_to_gene,
                        )
                        for selected in result["selected_indices"]
                    ]
                )
                if probe_ids is not None and probe_to_gene is not None
                else None
            )
            rows.append(
                {
                    "Method": method,
                    "lambda_c": lambda_c,
                    "k": top_k,
                    "weighting": weighting,
                    "Balanced accuracy": (
                        f"{result['mean_balanced_accuracy']:.4f} ± "
                        f"{result['std_balanced_accuracy']:.4f}"
                    ),
                    "Macro F1": (f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}"),
                    "Mean covered pathways": f"{result['mean_unique_pathways']:.2f}",
                    "C1": f"{np.mean([row[0] for row in hit_rows]):.4f}",
                    "C2": f"{np.mean([row[1] for row in hit_rows]):.4f}",
                    "C3": f"{np.mean([row[2] for row in hit_rows]):.4f}",
                    "Mean pathways/gene": (f"{np.mean([row[0] for row in degree_rows]):.4f}"),
                    "Max pathways/gene": (f"{np.max([row[1] for row in degree_rows]):.4f}"),
                    "Feature Jaccard": f"{result['jaccard_stability']:.4f}",
                    "Feature Kuncheva": f"{result['kuncheva_stability']:.4f}",
                    "Feature Nogueira": f"{result['nogueira_stability']:.4f}",
                    "Pathway Jaccard h=1": pathway_row["Pathway Jaccard h=1"],
                    "Pathway Jaccard h=2": pathway_row["Pathway Jaccard h=2"],
                    "Pathway Jaccard h=3": pathway_row["Pathway Jaccard h=3"],
                    "Pathway Nogueira h=1": pathway_row["Pathway Nogueira h=1"],
                    "Pathway Nogueira h=2": pathway_row["Pathway Nogueira h=2"],
                    "Pathway Nogueira h=3": pathway_row["Pathway Nogueira h=3"],
                    "Mean abs correlation": (f"{result['mean_absolute_correlation']:.4f}"),
                    "Weighted pathway coverage": (
                        f"{result['mean_weighted_pathway_coverage']:.4f}"
                    ),
                    "Top-one concentration": f"{top1:.4f}",
                    "Top-five concentration": f"{top5:.4f}",
                    "coverage_dominant_step_rate": (
                        f"{_coverage_dominant_step_rate(result['selector_history'], lambda_c):.4f}"
                    ),
                    "coverage_induced_selection_rate": (
                        f"{_coverage_induced_selection_rate_from_result(result):.4f}"
                    ),
                    "Unique mapped genes": (
                        f"{unique_genes:.2f}" if unique_genes is not None else "N/A"
                    ),
                    "Unannotated proportion": (f"{result['mean_unannotated_gene_proportion']:.4f}"),
                    "Runtime (s)": f"{result['mean_runtime_seconds']:.4f}",
                }
            )
    return pd.DataFrame(rows)


def run_randomized_seed_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    randomization_seeds: list[int],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run M5 randomized across independent topology seeds."""
    rows: list[dict[str, Any]] = []
    for seed in randomization_seeds:
        randomized_H = randomize_incidence(H, seed=seed)
        result = run_repeated_nested_cv(
            X,
            y,
            selector_factory=lambda randomized_H=randomized_H: CoverageGreedySelector(
                H=randomized_H,
                top_k=50,
                lambda_c=0.5,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            param_grid={
                "selector__top_k": [50],
                "selector__lambda_c": [0.5],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            H=H,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_path=_checkpoint_path(
                checkpoint_dir,
                f"M5_Randomized_hypergraph_seed{seed}",
            ),
            resume=resume,
            show_progress=show_progress,
        )
        diagnostics = m5_randomized_diagnostics(
            result["selected_indices"],
            H,
            randomized_H,
            result["selector_history"],
            randomization_seed=seed,
        )
        diagnostics["balanced_accuracy"] = (
            f"{result['mean_balanced_accuracy']:.4f} ± {result['std_balanced_accuracy']:.4f}"
        )
        diagnostics["macro_f1"] = f"{result['mean_macro_f1']:.4f} ± {result['std_macro_f1']:.4f}"
        rows.append(diagnostics)
    return pd.DataFrame(rows)


def lambda_zero_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    top_k: int = 50,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Compare M1/M4 and M2/M5 at lambda_c=0 on identical outer folds."""
    methods = {
        "M1": (
            lambda: SelectKBest(score_func=f_classif, k=top_k),
            {"selector__k": [top_k], "classifier__C": CLASSIFIER_C_VALUES},
        ),
        "M4": (
            lambda: CoverageGreedySelector(
                H=H,
                top_k=top_k,
                lambda_c=0.0,
                relevance_mode="gene",
                weighting="sqrt",
            ),
            {
                "selector__top_k": [top_k],
                "selector__lambda_c": [0.0],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        "M2": (
            lambda: HypergraphPropagationSelector(
                H=H,
                top_k=top_k,
                propagation_weight=0.4,
            ),
            {
                "selector__top_k": [top_k],
                "selector__propagation_weight": [0.4],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        "M5": (
            lambda: CoverageGreedySelector(
                H=H,
                top_k=top_k,
                lambda_c=0.0,
                relevance_mode="propagated",
                weighting="sqrt",
            ),
            {
                "selector__top_k": [top_k],
                "selector__lambda_c": [0.0],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
        "M5_matched": (
            lambda: PropagatedTopKSelector(H=H, top_k=top_k),
            {
                "selector__top_k": [top_k],
                "classifier__C": CLASSIFIER_C_VALUES,
            },
        ),
    }
    results = {
        name: run_repeated_nested_cv(
            X,
            y,
            selector_factory=factory,
            param_grid=grid,
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            H=H,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_path=_checkpoint_path(checkpoint_dir, f"lambda_zero_{name}_k{top_k}"),
            resume=resume,
            show_progress=show_progress,
        )
        for name, (factory, grid) in methods.items()
    }

    annotated = np.asarray(H.sum(axis=1)).ravel() > 0
    outer_cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    rows: list[dict[str, Any]] = []
    for fold, (train_idx, _) in enumerate(outer_cv.split(X, y)):
        original, propagated = _rank_scores(X[train_idx], y[train_idx], H)
        original_stats = (
            float(original.min()),
            float(original.max()),
            float(original.mean()),
        )
        propagated_stats = (
            float(propagated.min()),
            float(propagated.max()),
            float(propagated.mean()),
        )
        row = {
            "fold": fold,
            "H_shape": str(H.shape),
            "candidate_feature_count": X.shape[1],
            "original_min": original_stats[0],
            "original_max": original_stats[1],
            "original_mean": original_stats[2],
            "propagated_min": propagated_stats[0],
            "propagated_max": propagated_stats[1],
            "propagated_mean": propagated_stats[2],
            "original_annotated_mean": float(original[annotated].mean()),
            "original_unannotated_mean": float(original[~annotated].mean()),
            "propagated_annotated_mean": float(propagated[annotated].mean()),
            "propagated_unannotated_mean": float(propagated[~annotated].mean()),
            "M1_vs_M4_equal": np.array_equal(
                results["M1"]["selected_indices"][fold],
                results["M4"]["selected_indices"][fold],
            ),
            "M2_vs_M5_equal": np.array_equal(
                results["M2"]["selected_indices"][fold],
                results["M5"]["selected_indices"][fold],
            ),
            "M5_vs_matched_equal": np.array_equal(
                results["M5"]["selected_indices"][fold],
                results["M5_matched"]["selected_indices"][fold],
            ),
            "M5_pathway_coverage": float(results["M5"]["fold_pathway_coverage"][fold]),
            "M2_pathway_coverage": float(results["M2"]["fold_pathway_coverage"][fold]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def run_p0_study(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    lambda_values: list[float],
    randomization_seeds: list[int],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Run the complete P0 consolidated, lambda, and seed experiments."""
    summary, comparisons, pathway = run_ablation_study(
        X,
        y,
        H,
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        probe_ids=probe_ids,
        probe_to_gene=probe_to_gene,
        n_jobs=n_jobs,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        show_progress=show_progress,
    )
    lambda_summary = run_lambda_sensitivity(
        X,
        y,
        H,
        lambda_values=lambda_values,
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        probe_ids=probe_ids,
        probe_to_gene=probe_to_gene,
        n_jobs=n_jobs,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        show_progress=show_progress,
    )
    seed_summary = run_randomized_seed_diagnostics(
        X,
        y,
        H,
        randomization_seeds=randomization_seeds,
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        n_jobs=n_jobs,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        show_progress=show_progress,
    )
    lambda_zero_summary = lambda_zero_diagnostics(
        X,
        y,
        H,
        n_splits=n_splits,
        n_repeats=n_repeats,
        inner_splits=inner_splits,
        random_state=random_state,
        n_jobs=n_jobs,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        show_progress=show_progress,
    )
    consolidated = pd.concat(
        [
            summary.assign(Experiment="M1-M5 ablation"),
            lambda_summary.assign(Experiment="lambda sensitivity"),
            seed_summary.assign(Experiment="randomization seeds"),
        ],
        ignore_index=True,
        sort=False,
    )
    return (
        summary,
        comparisons,
        pathway,
        lambda_summary,
        seed_summary,
        lambda_zero_summary,
        consolidated,
    )


def run_p1_study(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    k_values: list[int],
    weighting_schemes: list[str],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run M4/M5 feature-budget and pathway-weighting sensitivity."""
    frames: list[pd.DataFrame] = []
    for k in k_values:
        frame = run_lambda_sensitivity(
            X,
            y,
            H,
            lambda_values=[0.5],
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            top_k=k,
            weighting="sqrt",
            probe_ids=probe_ids,
            probe_to_gene=probe_to_gene,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
            show_progress=show_progress,
        )
        frames.append(frame.assign(Experiment="feature_budget", k_budget=k))
    for weighting in weighting_schemes:
        frame = run_lambda_sensitivity(
            X,
            y,
            H,
            lambda_values=[0.5],
            n_splits=n_splits,
            n_repeats=n_repeats,
            inner_splits=inner_splits,
            random_state=random_state,
            top_k=50,
            weighting=weighting,
            probe_ids=probe_ids,
            probe_to_gene=probe_to_gene,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
            show_progress=show_progress,
        )
        frames.append(frame.assign(Experiment="weighting", weighting_scheme=weighting))
    return pd.concat(frames, ignore_index=True, sort=False)


def run_m6_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    H: sparse.csr_matrix,
    *,
    lambda_values: list[float],
    n_splits: int = 5,
    n_repeats: int = 3,
    inner_splits: int = 3,
    random_state: int = 42,
    probe_ids: list[str] | None = None,
    probe_to_gene: Any | None = None,
    gene_to_pathways: Any | None = None,
    randomization_seeds: list[int] | None = None,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
    fold_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare M4 and M6a/M6b/M6c with fixed and tuned coefficients."""
    methods = [
        ("M4_original_raw", "m4", None),
        ("M4_normalized", "m4_normalized", None),
        ("M6a_Logarithmic", "m6a", "m6a"),
        ("M6b_Degree_capped_linear", "m6b", "m6b"),
        ("M6c_Degree_logarithmic", "m6c", "m6c"),
    ]
    summary_rows: list[dict[str, Any]] = []
    pathway_rows: list[dict[str, Any]] = []
    for name, method_kind, variant in methods:
        for tuning, values in (
            ("fixed", [0.5]),
            ("inner-CV tuned", lambda_values),
        ):
            checkpoint_name = f"{name}_{tuning}"
            if name == "M4_original_raw" and tuning == "fixed":
                checkpoint_name = "M4_Coverage_greedy_k50_lambda0.5_sqrt"
            elif name == "M4_normalized" and tuning == "fixed":
                checkpoint_name = "M4_normalized_k50_lambda0.5_sqrt"
            if method_kind == "m4":
                selector_factory = lambda: CoverageGreedySelector(
                    H=H,
                    top_k=50,
                    lambda_c=0.5,
                    relevance_mode="gene",
                    weighting="sqrt",
                )
            elif method_kind == "m4_normalized":
                selector_factory = lambda: CoverageGreedySelector(
                    H=H,
                    top_k=50,
                    lambda_c=0.5,
                    relevance_mode="gene",
                    weighting="sqrt",
                    coverage_normalization="max_initial",
                )
            else:
                selector_factory = lambda variant=variant: DiminishingCoverageSelector(
                    H=H,
                    top_k=50,
                    lambda_c=0.5,
                    variant=variant,
                    weighting="sqrt",
                    coverage_normalization="max_initial",
                )
            result = run_repeated_nested_cv(
                X,
                y,
                selector_factory=selector_factory,
                param_grid={
                    "selector__top_k": [50],
                    "selector__lambda_c": values,
                    "classifier__C": CLASSIFIER_C_VALUES,
                },
                n_splits=n_splits,
                n_repeats=n_repeats,
                inner_splits=inner_splits,
                random_state=random_state,
                H=H,
                n_jobs=n_jobs,
                cache_dir=cache_dir,
                checkpoint_path=_checkpoint_path(
                    checkpoint_dir,
                    checkpoint_name,
                ),
                feature_ids=probe_ids,
                gene_to_pathways=gene_to_pathways,
                probe_to_gene=probe_to_gene,
                experiment_metadata={"dataset_id": "Golub", "method": checkpoint_name},
                export_path=fold_dir / (checkpoint_name + ".csv") if fold_dir else None,
                resume=resume,
                show_progress=show_progress,
            )
            row = _complete_method_row(
                f"{name}__{tuning}",
                result,
                H,
                is_m6=method_kind not in {"m4", "m4_normalized"},
                probe_ids=probe_ids,
                probe_to_gene=probe_to_gene,
                gene_to_pathways=gene_to_pathways,
            )
            row["Tuning"] = tuning
            row["Mean selected lambda_c"] = (
                f"{np.mean([p['selector__lambda_c'] for p in result['best_params_by_fold']]):.4f}"
            )
            summary_rows.append(row)

            selected_sets = result["selected_indices"]
            for control_name, control_sets in (
                ("actual", selected_sets),
                (
                    "uniform_random",
                    random_feature_panels(
                        H,
                        panel_size=50,
                        n_runs=len(selected_sets),
                        seed=random_state,
                    ),
                ),
                (
                    "degree_matched",
                    annotation_degree_matched_panels(
                        H,
                        selected_sets,
                        seed=random_state,
                    ),
                ),
            ):
                pathway_rows.append(
                    _pathway_stability_row(
                        f"{name}__{tuning}__{control_name}",
                        control_sets,
                        H,
                        probe_ids,
                        probe_to_gene,
                    )
                )

    for variant in ("m6b", "m6c"):
        for seed in randomization_seeds or []:
            randomized_H = randomize_incidence(H, seed=seed)
            result = run_repeated_nested_cv(
                X,
                y,
                selector_factory=lambda randomized_H=randomized_H, variant=variant: (
                    DiminishingCoverageSelector(
                        H=randomized_H,
                        top_k=50,
                        lambda_c=0.5,
                        variant=variant,
                        weighting="sqrt",
                        coverage_normalization="max_initial",
                    )
                ),
                param_grid={
                    "selector__top_k": [50],
                    "selector__lambda_c": [0.5],
                    "classifier__C": CLASSIFIER_C_VALUES,
                },
                n_splits=n_splits,
                n_repeats=n_repeats,
                inner_splits=inner_splits,
                random_state=random_state,
                H=H,
                n_jobs=n_jobs,
                cache_dir=cache_dir,
                checkpoint_path=_checkpoint_path(
                    checkpoint_dir,
                    f"{variant}_random_seed{seed}",
                ),
                feature_ids=probe_ids,
                gene_to_pathways=gene_to_pathways,
                probe_to_gene=probe_to_gene,
                experiment_metadata={
                    "dataset_id": "Golub",
                    "method": f"{variant}_random_seed{seed}",
                },
                export_path=fold_dir / f"{variant}_random_seed{seed}.csv" if fold_dir else None,
                resume=resume,
                show_progress=show_progress,
            )
            row = _complete_method_row(
                f"{variant}_random_seed{seed}",
                result,
                H,
                is_m6=True,
                probe_ids=probe_ids,
                probe_to_gene=probe_to_gene,
                gene_to_pathways=gene_to_pathways,
            )
            row["Tuning"] = "fixed"
            row["Mean selected lambda_c"] = "0.5000"
            summary_rows.append(row)
    return pd.DataFrame(summary_rows), pd.DataFrame(pathway_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--lambda-values",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
    )
    parser.add_argument(
        "--randomization-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )
    parser.add_argument(
        "--p1-k-values",
        nargs="+",
        type=int,
        default=[20, 50, 100],
    )
    parser.add_argument(
        "--p1-weightings",
        nargs="+",
        default=["uniform", "sqrt", "inverse"],
    )
    parser.add_argument(
        "--m6-lambda-values",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path(".phase3-validation"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(GOLUB_PATH, compression="gzip")
    labels = (frame["target"].astype(str) == "AML").astype(int).to_numpy()
    expression = frame.drop(columns=["target"])
    probe_ids = list(expression.columns)
    X = expression.to_numpy(dtype=float)

    print(f"Loaded Golub reference: {X.shape[0]} samples × {X.shape[1]} probes")
    H, hashes = build_kegg_incidence(probe_ids)
    gene_to_pathways, _ = build_gene_pathway_memberships()
    probe_to_gene = load_probe_annotation(
        ANNOTATION_PATH,
        probe_column="Probe Set ID",
        gene_symbol_column="Gene Symbol",
    )
    print(f"H: {H.shape[0]} probes × {H.shape[1]} pathways; {H.nnz} memberships")
    for filename, digest in hashes.items():
        print(f"KEGG snapshot SHA-256 ({filename}): {digest}")

    (
        summary,
        comparisons,
        pathway_summary,
        lambda_summary,
        seed_summary,
        lambda_zero_summary,
        consolidated,
    ) = run_p0_study(
        X,
        labels,
        H,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        inner_splits=args.inner_splits,
        random_state=args.random_state,
        probe_ids=probe_ids,
        probe_to_gene=probe_to_gene,
        randomization_seeds=args.randomization_seeds,
        lambda_values=args.lambda_values,
        n_jobs=args.n_jobs,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        show_progress=not args.no_progress,
    )
    p1_summary = run_p1_study(
        X,
        labels,
        H,
        k_values=args.p1_k_values,
        weighting_schemes=args.p1_weightings,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        inner_splits=args.inner_splits,
        random_state=args.random_state,
        probe_ids=probe_ids,
        probe_to_gene=probe_to_gene,
        n_jobs=args.n_jobs,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        show_progress=not args.no_progress,
    )
    m6_summary, m6_pathway_summary = run_m6_evaluation(
        X,
        labels,
        H,
        fold_dir=args.results_dir / "folds",
        lambda_values=args.m6_lambda_values,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        inner_splits=args.inner_splits,
        random_state=args.random_state,
        probe_ids=probe_ids,
        probe_to_gene=probe_to_gene,
        gene_to_pathways=gene_to_pathways,
        randomization_seeds=args.randomization_seeds,
        n_jobs=args.n_jobs,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        show_progress=not args.no_progress,
    )
    print("\n========== ABLATION SUMMARY ==========")
    print(summary.to_string(index=False))
    print("\n========== PAIRED COMPONENT COMPARISONS ==========")
    print(comparisons.to_string(index=False))
    print("\n========== PATHWAY-LEVEL STABILITY ==========")
    print(pathway_summary.to_string(index=False))
    print("\n========== M4/M5 LAMBDA SENSITIVITY ==========")
    print(lambda_summary.to_string(index=False))
    print("\n========== M5 RANDOMIZATION-SEED DIAGNOSTICS ==========")
    print(seed_summary.to_string(index=False))
    print("\n========== LAMBDA-ZERO EQUIVALENCE ==========")
    print(lambda_zero_summary.to_string(index=False))
    print("\n========== P1 FEATURE BUDGET / WEIGHTING ==========")
    print(p1_summary.to_string(index=False))
    print("\n========== M4/M6 FIXED AND TUNED ==========")
    print(m6_summary.to_string(index=False))
    print("\n========== M4/M6 PATHWAY CONTROLS ==========")
    print(m6_pathway_summary.to_string(index=False))
    print("\n========== CONSOLIDATED P0 RESULTS ==========")
    print(consolidated.to_string(index=False))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_tables = {
        "p0_summary.csv": summary,
        "p0_comparisons.csv": comparisons,
        "p0_pathway_stability.csv": pathway_summary,
        "p0_lambda_sensitivity.csv": lambda_summary,
        "p0_randomization_seeds.csv": seed_summary,
        "p0_lambda_zero.csv": lambda_zero_summary,
        "p0_consolidated.csv": consolidated,
        "p1_feature_weighting.csv": p1_summary,
        "m6_summary.csv": m6_summary,
        "m6_pathway_controls.csv": m6_pathway_summary,
        "phase3_consolidated.csv": pd.concat(
            [
                consolidated.assign(Phase="P0"),
                p1_summary.assign(Phase="P1"),
                m6_summary.assign(Phase="M6"),
            ],
            ignore_index=True,
            sort=False,
        ),
    }
    for filename, table in result_tables.items():
        table.to_csv(args.results_dir / filename, index=False)
    print(f"\nSaved Phase 3 results to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
