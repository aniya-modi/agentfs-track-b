"""Independent tests for the pathway coverage-greedy implementation."""

from itertools import combinations

import numpy as np
import pytest
from scipy import sparse

from agentfs.coverage_greedy import CoverageGreedySelector, coverage_greedy
from agentfs.evaluation import (
    annotation_degree_metrics,
    build_experiment_fingerprint,
    gene_level_pathway_metrics,
    mean_absolute_pairwise_correlation,
    nogueira_stability_index,
    pathway_coverage_metrics,
    pathway_hit_coverage,
    pathway_jaccard_stability,
    pathway_nogueira_stability,
    pathway_selection_matrix,
    pathway_universe_audit,
    probe_annotation_audit,
    run_repeated_nested_cv,
    unique_mapped_gene_count,
)
from examples.ablation_feature_selectors import (
    _coverage_induced_selection_rate_from_result,
    annotation_degree_matched_panels,
    lambda_zero_diagnostics,
    m5_randomized_diagnostics,
    random_feature_panels,
    randomize_incidence,
    run_ablation_study,
    run_lambda_sensitivity,
    run_m6_evaluation,
    run_p1_study,
    run_randomized_seed_diagnostics,
)

RELEVANCE = np.array([0.98, 0.96, 0.94, 0.89, 0.85])
H = np.array(
    [
        [1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1],
    ]
)


def test_relevance_only():
    result = coverage_greedy(RELEVANCE, H, k=3, lambda_c=0)
    assert result["selected_indices"].tolist() == [0, 1, 2]


def test_coverage_can_change_winner_with_smaller_reward_component():
    relevance = np.array([0.9, 0.8, 0.7])
    H = sparse.csr_matrix(
        [
            [0, 0],
            [0, 0],
            [1, 0],
        ],
        dtype=float,
    )
    result = coverage_greedy(
        relevance,
        H,
        k=1,
        lambda_c=0.3,
        weighting="uniform",
    )
    first = result["history"][0]
    assert first["relevance_only_winner"] == 0
    assert first["gene_index"] == 2
    assert first["coverage_changed_winner"]
    assert first["relevance"] == 0.7
    assert first["relevance_rank"] == 3

    rate = _coverage_induced_selection_rate_from_result({"selector_history": [result["history"]]})
    assert rate == 1.0


def test_m4_normalization_uses_fixed_max_initial_denominator():
    relevance = np.array([0.9, 0.8, 0.7])
    H = sparse.csr_matrix(
        [
            [1, 0],
            [1, 1],
            [0, 1],
        ],
        dtype=float,
    )
    raw = coverage_greedy(
        relevance,
        H,
        k=2,
        lambda_c=0.5,
        weighting="uniform",
        coverage_normalization="none",
    )
    normalized = coverage_greedy(
        relevance,
        H,
        k=2,
        lambda_c=0.5,
        weighting="uniform",
        coverage_normalization="max_initial",
    )
    assert normalized["normalization_scale"] == pytest.approx(1.0 / 2.0)
    assert normalized["history"][0]["normalization_scale"] == pytest.approx(1.0 / 2.0)
    assert raw["history"][0]["coverage_gain"] >= normalized["history"][0]["coverage_gain"]


def test_pathway_coverage():
    result = coverage_greedy(
        RELEVANCE,
        H,
        k=3,
        lambda_c=0.2,
        weighting="uniform",
    )
    assert result["selected_indices"].tolist() == [0, 3, 4]
    assert result["n_covered"] == 5


def test_unique_genes():
    result = coverage_greedy(RELEVANCE, H, k=3)
    assert len(set(result["selected_indices"])) == 3


def test_diminishing_gains():
    result = coverage_greedy(RELEVANCE, H, k=5)
    gains = [item["marginal_gain"] for item in result["history"]]
    assert np.all(np.diff(gains) <= 1e-10)


def test_unannotated_gene():
    H_empty = np.zeros((5, 3))
    result = coverage_greedy(RELEVANCE, H_empty, k=3)
    assert result["selected_indices"].tolist() == [0, 1, 2]
    assert result["n_covered"] == 0


def test_k_one_selects_maximum_initial_gain():
    result = coverage_greedy(RELEVANCE, H, k=1)
    assert result["selected_indices"].tolist() == [3]


def test_k_p_selects_every_gene_once():
    result = coverage_greedy(RELEVANCE, H, k=5)
    assert sorted(result["selected_indices"].tolist()) == [0, 1, 2, 3, 4]


def test_empty_pathway_matrix_falls_back_to_relevance():
    result = coverage_greedy(RELEVANCE, np.zeros((5, 0)), k=3)
    assert result["selected_indices"].tolist() == [0, 1, 2]
    assert result["n_covered"] == 0


def test_weighting_schemes():
    H_small = np.array([[1, 1], [1, 0], [0, 1]])
    expected = {"sqrt": np.sqrt(2), "inverse": 1.0, "uniform": 2.0}
    for weighting, weighted_coverage in expected.items():
        result = coverage_greedy(
            np.zeros(3),
            H_small,
            k=1,
            lambda_c=1.0,
            weighting=weighting,
        )
        assert result["selected_indices"].tolist() == [0]
        assert result["weighted_coverage"] == pytest.approx(weighted_coverage)


def test_invalid_k():
    with pytest.raises(ValueError, match="Invalid k"):
        coverage_greedy(RELEVANCE, H, k=0)


def test_duplicate_membership_counts_once():
    H_duplicate = sparse.csr_matrix(H)
    H_duplicate.data[:] = 2.0
    duplicate_result = coverage_greedy(RELEVANCE, H_duplicate, k=3)
    dense_result = coverage_greedy(RELEVANCE, H, k=3)
    assert np.array_equal(
        duplicate_result["selected_indices"],
        dense_result["selected_indices"],
    )


def test_repeated_identical_inputs_are_deterministic():
    first = coverage_greedy(RELEVANCE, H, k=3)
    second = coverage_greedy(RELEVANCE, H, k=3)
    assert np.array_equal(first["selected_indices"], second["selected_indices"])


def test_greedy_meets_submodular_approximation_bound():
    relevance = np.array([0.9, 0.8, 0.7, 0.6])
    H_small = np.array(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 1],
        ]
    )
    k = 2
    result = coverage_greedy(
        relevance,
        H_small,
        k=k,
        lambda_c=0.5,
        weighting="uniform",
    )

    optimal = -np.inf
    for subset in combinations(range(len(relevance)), k):
        covered = np.any(H_small[list(subset), :] != 0, axis=0)
        objective = relevance[list(subset)].sum() + 0.5 * covered.sum()
        optimal = max(optimal, objective)

    assert result["objective"] >= (1.0 - 1.0 / np.e) * optimal


def test_coverage_greedy_selector_supports_gene_and_propagated_relevance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0

    for mode in ("gene", "propagated"):
        selector = CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.25,
            relevance_mode=mode,
        )
        transformed = selector.fit_transform(X, y)

        assert transformed.shape == (40, 3)
        assert selector.get_support(indices=True).shape == (3,)
        assert selector.selection_order_.shape == (3,)


def test_coverage_greedy_integrates_with_nested_cv():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0

    result = run_repeated_nested_cv(
        X,
        y,
        selector_factory=lambda: CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.5,
            relevance_mode="propagated",
            weighting="sqrt",
        ),
        param_grid={
            "selector__top_k": [3],
            "selector__lambda_c": [0.0, 0.1, 0.5],
            "classifier__C": [1.0],
        },
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )

    assert len(result["selected_indices"]) == 3
    assert all(indices.shape == (3,) for indices in result["selected_indices"])
    assert all(
        params["selector__lambda_c"] in {0.0, 0.1, 0.5} for params in result["best_params_by_fold"]
    )
    assert len(result["fold_accuracy"]) == 3
    assert len(result["fold_balanced_accuracy"]) == 3
    assert len(result["fold_macro_f1"]) == 3


def test_cached_and_uncached_nested_cv_agree(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0

    def factory():
        return CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.5,
            relevance_mode="propagated",
            weighting="sqrt",
        )

    grid = {
        "selector__top_k": [3],
        "selector__lambda_c": [0.0, 0.5],
        "classifier__C": [1.0],
    }
    uncached = run_repeated_nested_cv(
        X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        use_pipeline_cache=False,
        show_progress=False,
    )
    cached = run_repeated_nested_cv(
        X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        cache_dir=tmp_path / "pipeline-cache",
        use_pipeline_cache=True,
        show_progress=False,
    )
    assert uncached["mean_balanced_accuracy"] == cached["mean_balanced_accuracy"]
    assert all(
        np.array_equal(first, second)
        for first, second in zip(
            uncached["selected_indices"],
            cached["selected_indices"],
        )
    )


def test_fold_export_contains_local_predictions(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0
    export_path = tmp_path / "fold-results.csv"

    result = run_repeated_nested_cv(
        X,
        y,
        selector_factory=lambda: CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.5,
            relevance_mode="propagated",
            weighting="sqrt",
        ),
        param_grid={
            "selector__top_k": [3],
            "selector__lambda_c": [0.5],
            "classifier__C": [1.0],
        },
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        feature_ids=[f"p{i}" for i in range(8)],
        experiment_metadata={"dataset_id": "test", "method": "m5"},
        export_path=export_path,
        show_progress=False,
    )
    assert export_path.exists()
    assert len(result["fold_records"]) == 3
    assert all(record["selected_probe_ids"] for record in result["fold_records"])
    assert all(
        len(record["outer_test_indices"]) == len(record["true_labels"])
        for record in result["fold_records"]
    )


def test_checkpoint_resume(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0
    checkpoint = tmp_path / "checkpoint.pkl"

    def factory():
        return CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.5,
            relevance_mode="propagated",
            weighting="sqrt",
        )

    grid = {
        "selector__top_k": [3],
        "selector__lambda_c": [0.5],
        "classifier__C": [1.0],
    }
    first = run_repeated_nested_cv(
        X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        checkpoint_path=checkpoint,
        show_progress=False,
    )
    resumed = run_repeated_nested_cv(
        X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        checkpoint_path=checkpoint,
        resume=True,
        show_progress=False,
    )
    assert resumed["mean_balanced_accuracy"] == first["mean_balanced_accuracy"]
    assert all(
        np.array_equal(first_selected, resumed_selected)
        for first_selected, resumed_selected in zip(
            first["selected_indices"],
            resumed["selected_indices"],
        )
    )


def test_checkpoint_fingerprint_invalidation(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0
    checkpoint = tmp_path / "experiment.pkl"

    def factory():
        return CoverageGreedySelector(
            H=H,
            top_k=3,
            lambda_c=0.5,
            relevance_mode="propagated",
            weighting="sqrt",
        )

    grid = {
        "selector__top_k": [3],
        "selector__lambda_c": [0.5],
        "classifier__C": [1.0],
    }
    first = run_repeated_nested_cv(
        X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        checkpoint_path=checkpoint,
        experiment_metadata={
            "dataset_id": "dataset-a",
            "method": "coverage-greedy",
            "code_version": "phase3-v1",
        },
        show_progress=False,
    )
    changed_X = X.copy()
    changed_X[0, 0] += 0.01
    second = run_repeated_nested_cv(
        changed_X,
        y,
        selector_factory=factory,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        n_jobs=1,
        checkpoint_path=checkpoint,
        resume=True,
        experiment_metadata={
            "dataset_id": "dataset-a",
            "method": "coverage-greedy",
            "code_version": "phase3-v1",
        },
        show_progress=False,
    )
    assert checkpoint.exists()
    assert second["checkpoint_path"] != str(checkpoint)
    assert second["experiment_fingerprint"] != first["experiment_fingerprint"]


def test_experiment_fingerprint_invalidates_compatible_changes():
    X = np.arange(40 * 8, dtype=float).reshape(40, 8)
    y = np.array([0] * 20 + [1] * 20)
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0
    grid = {"selector__top_k": [3], "classifier__C": [1.0]}
    base = build_experiment_fingerprint(
        X,
        y,
        feature_ids=[f"f{i}" for i in range(8)],
        H=H,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        random_state=42,
        experiment_metadata={"method": "coverage-greedy"},
    )
    changed_grid = build_experiment_fingerprint(
        X,
        y,
        feature_ids=[f"f{i}" for i in range(8)],
        H=H,
        param_grid={"selector__top_k": [4], "classifier__C": [1.0]},
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        random_state=42,
        experiment_metadata={"method": "coverage-greedy"},
    )
    H_changed = sparse.csr_matrix(np.eye(8, 4))
    changed_H = build_experiment_fingerprint(
        X,
        y,
        feature_ids=[f"f{i}" for i in range(8)],
        H=H_changed,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        random_state=42,
        experiment_metadata={"method": "coverage-greedy"},
    )
    changed_version = build_experiment_fingerprint(
        X,
        y,
        feature_ids=[f"f{i}" for i in range(8)],
        H=H,
        param_grid=grid,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        random_state=42,
        experiment_metadata={
            "method": "coverage-greedy",
            "code_version": "phase3-v2",
        },
    )
    assert base != changed_grid
    assert base != changed_H
    assert base != changed_version


def test_randomized_incidence_preserves_degrees():
    H = sparse.csr_matrix(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 1, 1],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    randomized = randomize_incidence(H, seed=42)

    assert np.array_equal(
        np.asarray(H.sum(axis=1)).ravel(),
        np.asarray(randomized.sum(axis=1)).ravel(),
    )
    assert np.array_equal(
        np.asarray(H.sum(axis=0)).ravel(),
        np.asarray(randomized.sum(axis=0)).ravel(),
    )
    assert randomized.nnz == H.nnz


def test_random_and_degree_matched_panels():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    random_panels = random_feature_panels(
        H,
        panel_size=2,
        n_runs=3,
        seed=42,
    )
    assert len(random_panels) == 3
    assert all(len(panel) == 2 for panel in random_panels)

    reference = [np.array([0, 2]), np.array([1, 3])]
    matched_panels = annotation_degree_matched_panels(
        H,
        reference,
        seed=42,
    )
    reference_degrees = np.asarray(H.sum(axis=1)).ravel()[reference[0]]
    matched_degrees = np.asarray(H.sum(axis=1)).ravel()[matched_panels[0]]
    assert sorted(reference_degrees.tolist()) == sorted(matched_degrees.tolist())


def test_m5_randomized_diagnostics():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    randomized = randomize_incidence(H, seed=42)
    selected_sets = [
        np.array([0, 1]),
        np.array([0, 2]),
        np.array([1, 3]),
    ]
    history = [
        [
            {"relevance": 0.8, "marginal_gain": 1.0},
            {"relevance": 0.7, "marginal_gain": 0.8},
        ]
    ] * 3
    diagnostics = m5_randomized_diagnostics(
        selected_sets,
        H,
        randomized,
        history,
        randomization_seed=42,
    )
    assert diagnostics["unique_feature_panels"] == 3
    assert diagnostics["unique_pathway_masks"] == 2
    assert diagnostics["intersection_feature_count"] == 0
    assert diagnostics["pathways_covered_every_fold"] == 2
    assert diagnostics["pathways_never_covered"] == 0
    assert diagnostics["changed_memberships"] > 0
    assert diagnostics["row_degrees_preserved"]
    assert diagnostics["pathway_degrees_preserved"]
    assert diagnostics["coverage_dominant_steps"] == 0
    assert diagnostics["relevance_dominant_steps"] == 6


def test_lambda_zero_equivalence_diagnostics():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 8))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(8, 4, density=0.5, format="csr", random_state=42)
    H.data[:] = 1.0
    diagnostics = lambda_zero_diagnostics(
        X,
        y,
        H,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
        top_k=3,
    )
    assert len(diagnostics) == 3
    assert diagnostics["M1_vs_M4_equal"].all()
    assert not diagnostics["M2_vs_M5_equal"].any()
    assert diagnostics["M5_vs_matched_equal"].all()
    assert (diagnostics["M5_pathway_coverage"] > 0).all()


def test_nogueira_stability_identical_and_disjoint_sets():
    identical = [np.array([0, 1]), np.array([0, 1])]
    disjoint = [np.array([0, 1]), np.array([2, 3])]
    assert nogueira_stability_index(identical, 4) == pytest.approx(1.0)
    assert nogueira_stability_index(disjoint, 4) == pytest.approx(-1.0)


def test_nogueira_stability_matches_mean_pairwise_kuncheva():
    selected_sets = [
        np.array([0, 1, 2]),
        np.array([0, 2, 4]),
        np.array([1, 2, 5]),
        np.array([0, 1, 5]),
    ]
    from agentfs.evaluation import kuncheva_stability_index

    assert nogueira_stability_index(selected_sets, 8) == pytest.approx(
        kuncheva_stability_index(selected_sets, 8),
        abs=1e-12,
    )


def test_nogueira_stability_rejects_fewer_than_two_runs():
    with pytest.raises(ValueError, match="At least two runs"):
        nogueira_stability_index([np.array([0, 1])], 4)


def test_nogueira_stability_random_selections_near_zero():
    rng = np.random.default_rng(42)
    selected_sets = [np.sort(rng.choice(100, size=50, replace=False)) for _ in range(15)]
    assert abs(nogueira_stability_index(selected_sets, 100)) < 0.05


def test_mean_absolute_correlation_handles_constant_feature():
    X = np.array(
        [
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 4.0],
            [1.0, 3.0, 6.0],
        ]
    )
    assert mean_absolute_pairwise_correlation(X, [0, 1]) == 0.0
    assert mean_absolute_pairwise_correlation(X, [1, 2]) == pytest.approx(1.0)


def test_pathway_coverage_metrics():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [0, 1, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )
    count, coverage, weighted, unannotated = pathway_coverage_metrics(
        H, [0, 1], weighting="uniform"
    )
    assert count == 3.0
    assert coverage == 1.0
    assert weighted == 1.0
    assert unannotated == 0.0

    count, coverage, weighted, unannotated = pathway_coverage_metrics(H, [2], weighting="uniform")
    assert count == 0.0
    assert coverage == 0.0
    assert weighted == 0.0
    assert unannotated == 1.0


def test_pathway_stability_min_hits():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    selected_sets = [np.array([0, 1]), np.array([0, 1])]
    assert pathway_jaccard_stability(selected_sets, H, min_hits=1) == 1.0
    assert pathway_jaccard_stability(selected_sets, H, min_hits=2) == 1.0
    assert np.isnan(pathway_jaccard_stability(selected_sets, H, min_hits=3))
    assert pathway_nogueira_stability(selected_sets, H, min_hits=1) == 1.0
    assert pathway_nogueira_stability(selected_sets, H, min_hits=2) == 1.0
    assert np.isnan(pathway_nogueira_stability(selected_sets, H, min_hits=3))


def test_pathway_selection_matrix_counts_hits():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    matrix = pathway_selection_matrix(
        [np.array([0, 1]), np.array([0, 2])],
        H,
        min_hits=2,
    )
    assert np.array_equal(matrix, np.array([[1, 0, 0], [0, 1, 0]]))


def test_annotation_degree_diagnostics():
    H = sparse.csr_matrix(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )
    mean, maximum, median, two_hit, three_hit = annotation_degree_metrics(
        H,
        [0, 1, 2],
    )
    assert mean == pytest.approx(4.0 / 3.0)
    assert maximum == 2.0
    assert median == 2.0
    assert two_hit == 2
    assert three_hit == 0

    assert pathway_hit_coverage(H, [0, 1]) == pytest.approx((1.0, 1.0 / 3.0, 0.0))


def test_unique_mapped_gene_count():
    probe_ids = ["p1", "p2", "p3"]
    mapping = {
        "p1": ["GENE_A", "GENE_B"],
        "p2": ["gene_a"],
        "p3": ["GENE_C"],
    }
    assert unique_mapped_gene_count(probe_ids, [0, 1, 2], mapping) == 3


def test_probe_and_gene_level_annotation_audit():
    probe_ids = ["p1", "p2", "p3", "p4"]
    mapping = {
        "p1": ["GENE_A", "GENE_B"],
        "p2": ["GENE_A"],
        "p3": ["GENE_C"],
        "p4": [],
    }
    gene_to_pathways = {
        "GENE_A": {"P1", "P2"},
        "GENE_B": {"P2"},
        "GENE_C": {"P3"},
    }
    audit = probe_annotation_audit(
        probe_ids,
        [0, 1, 2, 3],
        mapping,
        gene_to_pathways,
    )
    assert audit["selected_probe_count"] == 4
    assert audit["selected_annotated_probe_count"] == 3
    assert audit["selected_unannotated_probe_count"] == 1
    assert audit["unique_mapped_gene_symbols"] == 3
    assert audit["multiple_gene_probe_count"] == 1
    assert audit["duplicate_probe_gene_count"] == 1
    assert audit["unique_mapped_annotated_genes"] == 3

    metrics = gene_level_pathway_metrics(
        probe_ids,
        [0, 1, 2, 3],
        mapping,
        gene_to_pathways,
    )
    assert metrics["available"]
    assert metrics["unique_genes"] == 3
    assert metrics["c1"] == 1.0
    assert metrics["c2"] == pytest.approx(1.0 / 3.0)
    assert metrics["c3"] == 0.0

    excluding_ambiguous = gene_level_pathway_metrics(
        probe_ids,
        [0, 1, 2, 3],
        mapping,
        gene_to_pathways,
        include_ambiguous=False,
    )
    assert excluding_ambiguous["unique_genes"] == 2


def test_pathway_universe_audit():
    H = sparse.csr_matrix(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=float,
    )
    assert pathway_universe_audit(H) == {
        "total_pathway_columns": 3,
        "non_empty_available_pathways": 2,
        "empty_pathways": 1,
    }


def test_ablation_study_smoke():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 60))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(60, 5, density=0.15, format="csr", random_state=42)
    H.data[:] = 1.0

    summary, comparisons, pathway_summary = run_ablation_study(
        X,
        y,
        H,
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )

    assert len(summary) == 7
    assert len(comparisons) == 7
    assert len(pathway_summary) == 21
    assert set(comparisons["Comparison"]) == {
        "M1_vs_M2",
        "M1_vs_M4",
        "M2_vs_M5",
        "M3_vs_M5",
        "M4_vs_M5",
        "M5_real_vs_random",
        "M5_real_vs_no_hypergraph",
    }

    m1 = summary.loc[summary["Method"] == "M1_F-score_top-k"].iloc[0]
    m5_no = summary.loc[summary["Method"] == "M5_No_hypergraph"].iloc[0]
    for column in (
        "Accuracy",
        "Balanced accuracy",
        "Macro F1",
        "Jaccard",
        "Kuncheva",
        "Nogueira",
        "Mean abs correlation",
        "Mean covered pathways",
        "Mean pathway coverage",
        "Mean sqrt-weighted coverage",
        "Mean unannotated-gene proportion",
    ):
        assert m1[column] == m5_no[column]


def test_p0_lambda_and_seed_sweeps_smoke():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 60))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(60, 5, density=0.15, format="csr", random_state=42)
    H.data[:] = 1.0

    lambda_summary = run_lambda_sensitivity(
        X,
        y,
        H,
        lambda_values=[0.0, 0.5],
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )
    seed_summary = run_randomized_seed_diagnostics(
        X,
        y,
        H,
        randomization_seeds=[42, 43],
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )

    assert len(lambda_summary) == 4
    assert len(seed_summary) == 2
    assert set(seed_summary["randomization_seed"]) == {42, 43}
    assert all(seed_summary["unique_feature_panels"] >= 1)


def test_p1_feature_budget_and_weighting_smoke():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 60))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(60, 5, density=0.15, format="csr", random_state=42)
    H.data[:] = 1.0
    summary = run_p1_study(
        X,
        y,
        H,
        k_values=[20, 50],
        weighting_schemes=["sqrt", "inverse"],
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )
    assert len(summary) == 8
    assert set(summary["Experiment"]) == {"feature_budget", "weighting"}
    assert {"Balanced accuracy", "Feature Jaccard", "C1", "C2", "C3"} <= set(summary.columns)


def test_m6_evaluation_smoke():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 60))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, :3] += 3.0
    H = sparse.random(60, 5, density=0.15, format="csr", random_state=42)
    H.data[:] = 1.0
    summary, pathway = run_m6_evaluation(
        X,
        y,
        H,
        lambda_values=[0.0, 0.5],
        n_splits=3,
        n_repeats=1,
        inner_splits=2,
    )
    assert len(summary) == 10
    assert len(pathway) == 30
    assert set(summary["Tuning"]) == {"fixed", "inner-CV tuned"}
    assert {"C1", "C2", "C3", "Feature Jaccard", "Runtime (s)"} <= set(summary.columns)
