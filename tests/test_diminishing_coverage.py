"""Tests for M6 diminishing-return coverage selectors."""

from itertools import combinations

import numpy as np
import pytest
from scipy import sparse

from agentfs.diminishing_coverage import (
    DiminishingCoverageSelector,
    diminishing_coverage_greedy,
)
from agentfs.hypergraph_experiments import compute_relevance


def _small_instance():
    relevance = np.array([0.9, 0.8, 0.7, 0.6])
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    return relevance, H


@pytest.mark.parametrize("variant", ["m6a", "m6b", "m6c"])
def test_sparse_dense_equivalence_and_determinism(variant):
    relevance, H = _small_instance()
    dense = diminishing_coverage_greedy(
        relevance,
        H.toarray(),
        k=3,
        lambda_c=0.5,
        variant=variant,
    )
    sparse_result = diminishing_coverage_greedy(
        relevance,
        H,
        k=3,
        lambda_c=0.5,
        variant=variant,
    )
    repeated = diminishing_coverage_greedy(
        relevance,
        H,
        k=3,
        lambda_c=0.5,
        variant=variant,
    )
    assert np.array_equal(dense["selected_indices"], sparse_result["selected_indices"])
    assert np.array_equal(repeated["selected_indices"], sparse_result["selected_indices"])


def test_empty_incidence_and_unannotated_features():
    relevance = np.array([0.9, 0.8, 0.7])
    H = sparse.csr_matrix((3, 0), dtype=float)
    result = diminishing_coverage_greedy(relevance, H, k=3, lambda_c=0.5)
    assert result["selected_indices"].tolist() == [0, 1, 2]
    assert result["n_covered"] == 0

    H_mixed = sparse.csr_matrix(
        [
            [1, 0],
            [0, 0],
            [0, 1],
        ],
        dtype=float,
    )
    result = diminishing_coverage_greedy(
        relevance,
        H_mixed,
        k=2,
        lambda_c=0.0,
    )
    assert result["selected_indices"].tolist() == [0, 1]


def test_degree_weighting_and_diminishing_returns():
    relevance = np.zeros(3)
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    m6b = diminishing_coverage_greedy(
        relevance,
        H,
        k=3,
        lambda_c=1.0,
        variant="m6b",
    )
    m6c = diminishing_coverage_greedy(
        relevance,
        H,
        k=3,
        lambda_c=1.0,
        variant="m6c",
    )
    assert m6b["selected_indices"].shape == (3,)
    assert m6c["selected_indices"].shape == (3,)
    gains = [item["raw_coverage_gain"] for item in m6c["history"]]
    assert np.all(np.diff(gains) <= 1e-10)


def test_direct_objective_matches_incremental_gains():
    relevance, H = _small_instance()
    result = diminishing_coverage_greedy(
        relevance,
        H,
        k=3,
        lambda_c=0.5,
        variant="m6c",
        coverage_normalization="max_initial",
    )
    incremental = sum(item["marginal_gain"] for item in result["history"])
    assert incremental == pytest.approx(result["objective"], abs=1e-12)
    assert result["normalization_scale"] > 0


def test_monotonicity_and_exhaustive_approximation_bound():
    relevance, H = _small_instance()
    result = diminishing_coverage_greedy(
        relevance,
        H,
        k=2,
        lambda_c=0.5,
        variant="m6c",
    )
    objectives = [
        relevance[index] + 0.5 * np.log1p(np.asarray(H[index].sum(axis=0)).ravel()).sum()
        for index in result["selected_indices"]
    ]
    assert np.all(np.diff(objectives) <= 1e-10)

    optimal = -np.inf
    for subset in combinations(range(len(relevance)), 2):
        counts = np.asarray(H[list(subset)].sum(axis=0)).ravel()
        objective = relevance[list(subset)].sum() + 0.5 * np.log1p(counts).sum()
        optimal = max(optimal, objective)
    assert result["objective"] >= (1.0 - 1.0 / np.e) * optimal


def test_sklearn_selector_and_fold_local_relevance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0

    selector = DiminishingCoverageSelector(
        H=H,
        top_k=3,
        lambda_c=0.5,
        variant="m6c",
    )
    selector.fit(X, y)
    assert selector.get_support(indices=True).shape == (3,)
    assert np.array_equal(selector.scores_, compute_relevance(X, y))
    assert selector.raw_scores_["objective"] >= 0


def test_fold_local_relevance_does_not_use_outer_test_labels():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 8))
    y_train = np.array([0] * 20 + [1] * 20)
    X_train[20:, :3] += 3.0
    X_test = rng.normal(size=(10, 8))
    y_test = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0

    selector = DiminishingCoverageSelector(H=H, top_k=3, variant="m6c")
    selector.fit(X_train, y_train)
    expected = compute_relevance(X_train, y_train)
    full_data = np.vstack([X_train, X_test])
    full_labels = np.concatenate([y_train, y_test])
    leaked = compute_relevance(full_data, full_labels)

    assert np.array_equal(selector.scores_, expected)
    assert not np.array_equal(selector.scores_, leaked)


def test_invalid_unique_indices_and_normalization():
    relevance, H = _small_instance()
    with pytest.raises(ValueError, match="Invalid k"):
        diminishing_coverage_greedy(relevance, H, k=0)
    with pytest.raises(ValueError, match="Unknown coverage normalization"):
        diminishing_coverage_greedy(
            relevance,
            H,
            k=2,
            coverage_normalization="bad",
        )
    result = diminishing_coverage_greedy(relevance, H, k=4)
    assert len(set(result["selected_indices"])) == 4
