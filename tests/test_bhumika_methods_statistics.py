import unittest

import numpy as np
from scipy import sparse
from sklearn.feature_selection import f_classif

from agentfs.baseline_selectors import (
    ElasticNetSelector,
    FoldLocalVarianceScreen,
    GeneSymbolLLMSelector,
    LassoSelector,
    MRMRSelector,
    OllamaGeneSymbolScorer,
    PairwiseGraphSelector,
    PathwayGroupLassoSelector,
    PromptedGeneSymbolScorer,
    RandomForestImportanceSelector,
    ReliefFSelector,
    SVMRFESelector,
)
from agentfs.evaluation import run_repeated_nested_cv
from agentfs.schemas import FeatureSelectionConfig
from agentfs.tool_registry import FeatureSelectionToolRegistry
from agentfs.statistics import (
    corrected_resampled_t_test,
    friedman_with_posthoc,
    nogueira_stability_index,
)


class BhumikaMethodsStatisticsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.y = np.repeat([0, 1, 2], 20)
        self.X = rng.normal(size=(60, 24))
        self.X[:, :3] += self.y[:, None] * 1.5

    def test_baselines_obey_selector_api(self):
        selectors = [
            ReliefFSelector(top_k=5, n_neighbors=3),
            SVMRFESelector(top_k=5, step=0.5),
            ElasticNetSelector(top_k=5),
            RandomForestImportanceSelector(top_k=5, n_estimators=30),
            MRMRSelector(top_k=5, candidate_pool=12),
            LassoSelector(top_k=5),
        ]
        for selector in selectors:
            with self.subTest(selector=type(selector).__name__):
                selector.fit(self.X, self.y)
                self.assertEqual(len(selector.get_support(indices=True)), 5)
                self.assertEqual(selector.transform(self.X).shape, (60, 5))

    def test_pairwise_graph_keeps_relevance_without_pathway_evidence(self):
        H = sparse.csr_matrix((np.ones(5), (np.arange(5), np.zeros(5))), shape=(24, 1))
        selector = PairwiseGraphSelector(H=H, top_k=5, graph_weight=0.9).fit(self.X, self.y)
        self.assertEqual(len(selector.no_pathway_evidence_), 19)
        expected, _ = f_classif(self.X, self.y)
        expected = np.nan_to_num(expected, nan=0.0)
        expected /= expected.max()
        np.testing.assert_allclose(
            selector.scores_[selector.no_pathway_evidence_],
            expected[selector.no_pathway_evidence_],
        )

    def test_pathway_group_lasso_fits_overlapping_groups(self):
        H = sparse.csr_matrix((
            np.ones(8),
            (np.array([0, 1, 2, 3, 3, 4, 5, 6]), np.array([0, 0, 0, 0, 1, 1, 1, 1])),
        ), shape=(24, 2))
        selector = PathwayGroupLassoSelector(H, top_k=5, max_iter=200, tolerance=1e-4).fit(self.X, self.y)
        self.assertEqual(len(selector.get_support(indices=True)), 5)
        self.assertEqual(selector.group_count_, 19)  # two pathways + 17 unannotated singleton groups
        self.assertEqual(selector.transform(self.X).shape, (60, 5))
        self.assertTrue(selector.optimization_success_)

    def test_variance_screen_is_fold_local_and_maps_indices_back(self):
        H = sparse.eye(self.X.shape[1], format="csr")
        selector = FoldLocalVarianceScreen(
            PairwiseGraphSelector(H=H, top_k=4), max_features=8
        ).fit(self.X, self.y)
        self.assertEqual(len(selector.candidate_indices_), 8)
        self.assertEqual(len(selector.get_support(indices=True)), 4)
        self.assertEqual(selector.transform(self.X).shape, (60, 4))
        self.assertTrue(np.all(selector.get_support(indices=True) < self.X.shape[1]))

    def test_llm_selector_receives_only_gene_symbols(self):
        seen = []

        def score(symbols):
            seen.append(tuple(symbols))
            return np.arange(len(symbols), dtype=float)

        symbols = [f"GENE{i}" for i in range(self.X.shape[1])]
        selector = GeneSymbolLLMSelector(symbols, score, top_k=4).fit(self.X)
        self.assertEqual(seen, [tuple(symbols)])
        self.assertEqual(len(selector.get_support(indices=True)), 4)

    def test_prompt_scorer_batches_symbols_only_and_validates_output(self):
        seen = []

        def invoke(prompt):
            import json
            payload = json.loads(prompt)
            seen.append(payload)
            return {"scores": [
                {"index": item["index"], "score": 0.5}
                for item in payload["items"]
            ]}

        scorer = PromptedGeneSymbolScorer(invoke, batch_size=2)
        scores = scorer(["TP53", "BRCA1", "EGFR"])
        np.testing.assert_allclose(scores, [0.5, 0.5, 0.5])
        self.assertEqual([len(batch["items"]) for batch in seen], [2, 1])
        self.assertTrue(all(set(batch) == {"task", "items", "response_schema"} for batch in seen))
        self.assertEqual([item["gene_symbol"] for batch in seen for item in batch["items"]],
                         ["TP53", "BRCA1", "EGFR"])

    def test_ollama_adapter_uses_json_api_and_symbol_only_prompt(self):
        from unittest.mock import patch

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"response": '{"scores":[{"index":0,"score":0.8}] }'}

        with patch("requests.post", return_value=Response()) as post:
            scores = OllamaGeneSymbolScorer(model="local-test", batch_size=2)(["TP53"])
        np.testing.assert_allclose(scores, [0.8])
        args, kwargs = post.call_args
        self.assertEqual(args[0], "http://localhost:11434/api/generate")
        self.assertEqual(kwargs["json"]["model"], "local-test")
        self.assertIn("TP53", kwargs["json"]["prompt"])
        self.assertNotIn("expression", kwargs["json"]["prompt"])

    def test_knockoff_independent_screen_uses_disjoint_rows_and_makes_no_claim(self):
        from unittest.mock import patch
        from agentfs import cascade_filter

        class MockKnockoff:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def forward(self, X, y, fdr):
                self.shape = X.shape
                self.W = np.zeros(X.shape[1])
                return np.zeros(X.shape[1], dtype=bool)

        with patch.object(cascade_filter, "KnockoffFilter", MockKnockoff):
            selector = cascade_filter.TwoStageKnockoffFilter(
                stage1_k=12, min_features=3, screen_fraction=0.3,
            ).fit(self.X, self.y)
        self.assertTrue(selector.independent_screening_)
        self.assertEqual(len(set(selector.screening_rows_) & set(selector.inference_rows_)), 0)
        self.assertFalse(selector.formal_fdr_claim_)
        self.assertIn("estimated Gaussian", selector.fdr_limitations_)

    def test_registry_schema_accepts_new_method(self):
        config = FeatureSelectionConfig(method="relief_f", k=5)
        self.assertEqual(config.method, "relief_f")

    def test_new_selectors_run_through_shared_registry(self):
        H = sparse.csr_matrix((np.ones(12), (np.arange(12), np.arange(12) % 3)),
                              shape=(self.X.shape[1], 3))
        seen = []

        def scorer(symbols):
            seen.append(tuple(symbols))
            return np.arange(len(symbols), dtype=float)

        registry = FeatureSelectionToolRegistry(H=H, llm_symbol_scorer=scorer)
        symbols = [f"GENE{i}" for i in range(self.X.shape[1])]
        methods = ["pairwise_graph", "pathway_group_lasso", "relief_f", "svm_rfe", "elastic_net",
                   "random_forest", "mrmr", "lasso"]
        for method in methods:
            result = registry.execute(
                FeatureSelectionConfig(method=method, k=5, two_stage_cascade=False),
                self.X, self.y,
            )
            with self.subTest(method=method):
                self.assertEqual(result.k_selected, 5)
        llm_result = registry.execute(
            FeatureSelectionConfig(method="llm_select", k=5, two_stage_cascade=False),
            self.X, self.y, gene_symbols=symbols,
        )
        self.assertEqual(llm_result.k_selected, 5)
        self.assertEqual(seen, [tuple(symbols)])

    def test_stability_and_corrected_test(self):
        self.assertAlmostEqual(nogueira_stability_index([[0, 1]] * 3, 6), 1.0)
        result = corrected_resampled_t_test(
            [0.9, 0.8, 0.85], [0.7, 0.7, 0.7], test_train_ratio=0.25
        )
        self.assertAlmostEqual(result["mean_difference"], 0.15)
        self.assertLess(result["ci_low"], result["ci_high"])

    def test_fixed_configuration_cv_reports_new_metrics(self):
        X, y = self.X[:40, :12], np.repeat([0, 1], 20)
        X[20:, :2] += 2
        from sklearn.model_selection import RepeatedStratifiedKFold
        splits = list(RepeatedStratifiedKFold(
            n_splits=2, n_repeats=1, random_state=42
        ).split(X, y))
        result = run_repeated_nested_cv(
            X, y, lambda: PairwiseGraphSelector(H=sparse.eye(12), top_k=5),
            {"selector__top_k": [5], "classifier__C": [1.0]},
            n_splits=2, n_repeats=1, inner_splits=2,
            cv_splits=splits,
        )
        self.assertEqual(len(result["fold_metrics"]), 2)
        self.assertIn("accuracy_bootstrap_ci", result)
        self.assertIn("nogueira_stability", result)
        self.assertIsNotNone(result["mean_selected_pathway_coverage"])
        self.assertGreaterEqual(result["mean_selected_feature_redundancy"], 0.0)

    def test_friedman_posthoc_returns_adjusted_comparisons(self):
        scores = {
            "d1": {"a": 0.9, "b": 0.8, "c": 0.7},
            "d2": {"a": 0.8, "b": 0.7, "c": 0.6},
            "d3": {"a": 0.9, "b": 0.75, "c": 0.65},
        }
        result = friedman_with_posthoc(scores)
        self.assertEqual(len(result["posthoc_wilcoxon_holm"]), 3)
        self.assertTrue(all(0 <= item["p_adjusted_holm"] <= 1
                            for item in result["posthoc_wilcoxon_holm"]))


if __name__ == "__main__":
    unittest.main()
