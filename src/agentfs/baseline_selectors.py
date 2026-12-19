"""Leak-free baseline feature selectors (mRMR and L1-LASSO) for microarray CV."""

from __future__ import annotations

import json
import warnings
from typing import Any, Callable, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


class _TopKSelector(BaseEstimator, TransformerMixin):
    """Shared sklearn-compatible top-k transform and support API."""

    def _set_support(self, scores: np.ndarray, n_features: int) -> None:
        k = min(int(self.top_k), n_features)
        self.scores_ = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
        self.support_ = np.sort(np.argsort(-self.scores_, kind="mergesort")[:k])
        self.n_features_in_ = n_features

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask


class FoldLocalVarianceScreen(BaseEstimator, TransformerMixin):
    """Fit an unsupervised variance prescreen and downstream selector per fold.

    The wrapper keeps selected indices in the original feature space. If the
    wrapped selector uses pathway incidence ``H``, the matching rows are sliced
    with the training-fold candidate set.
    """

    def __init__(self, selector: BaseEstimator, max_features: int = 1000):
        self.selector = selector
        self.max_features = max_features

    def fit(self, X: Any, y: Any) -> FoldLocalVarianceScreen:
        X_arr = np.asarray(X, dtype=float)
        variances = np.nanvar(X_arr, axis=0)
        candidates = np.argsort(-np.nan_to_num(variances, nan=-np.inf), kind="mergesort")[: min(int(self.max_features), X_arr.shape[1])]
        fitted = clone(self.selector)
        parameters = fitted.get_params(deep=False)
        if "H" in parameters:
            H = parameters["H"]
            if H is not None:
                fitted.set_params(H=H[np.asarray(candidates, dtype=int), :])
        fitted.fit(X_arr[:, candidates], y)
        self.selector_ = fitted
        self.candidate_indices_ = np.asarray(candidates, dtype=int)
        self.support_ = self.candidate_indices_[fitted.get_support(indices=True)]
        self.n_features_in_ = X_arr.shape[1]
        self.scores_ = variances
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected a 2D matrix with {self.n_features_in_} features.")
        return X_arr[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask


class MRMRSelector(_TopKSelector):
    """Greedy MID mRMR using mutual information for relevance and redundancy.

    Continuous features are discretized into quantile bins fit on the current
    training fold. Candidate pooling is relevance-ranked to keep the pairwise
    mutual-information computation practical for high-dimensional data.
    """

    def __init__(self, top_k: int = 50, candidate_pool: int = 100, n_bins: int = 5, random_state: int = 42):
        self.top_k = top_k
        self.candidate_pool = candidate_pool
        self.n_bins = n_bins
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> MRMRSelector:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_features = X.shape[1]
        k = min(int(self.top_k), n_features)
        pool_size = min(n_features, max(k, int(self.candidate_pool)))

        # Discretized empirical mutual information for relevance. The same
        # training-fold bins are used for redundancy, giving an MI/MID criterion.
        discretizer = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy="quantile")
        binned_all = discretizer.fit_transform(X).astype(np.int32)
        classes, y_code = np.unique(y, return_inverse=True)
        y_one_hot = np.eye(len(classes), dtype=float)[y_code]
        relevance = np.zeros(n_features, dtype=float)
        for bin_id in range(self.n_bins):
            membership = (binned_all == bin_id).astype(float)
            joint = (membership.T @ y_one_hot) / X.shape[0]
            expected = membership.mean(axis=0)[:, None] * y_one_hot.mean(axis=0)[None, :]
            valid = joint > 0
            ratio = np.ones_like(joint)
            ratio[valid] = joint[valid] / expected[valid]
            relevance += np.where(valid, joint * np.log(ratio), 0.0).sum(axis=1)
        candidates = np.argsort(-relevance, kind="mergesort")[:pool_size]
        binned = binned_all[:, candidates]
        # Vectorized discrete MI tables; avoids tens of thousands of Python-level
        # metric calls when mRMR is refit inside repeated nested CV.
        one_hot = np.stack(
            [(binned == bin_id).astype(float) for bin_id in range(self.n_bins)], axis=2
        )
        redundancy = np.zeros((pool_size, pool_size), dtype=float)
        for bin_i in range(self.n_bins):
            left = one_hot[:, :, bin_i]
            left_marginal = left.mean(axis=0)
            for bin_j in range(self.n_bins):
                right = one_hot[:, :, bin_j]
                joint = (left.T @ right) / X.shape[0]
                expected = left_marginal[:, None] * right.mean(axis=0)[None, :]
                valid = joint > 0
                ratio = np.ones_like(joint)
                ratio[valid] = joint[valid] / expected[valid]
                redundancy += np.where(valid, joint * np.log(ratio), 0.0)
        self.redundancy_matrix_ = redundancy
        selected = [0]
        remaining = set(range(1, pool_size))
        while remaining and len(selected) < k:
            ranked = sorted(remaining)
            red = redundancy[np.ix_(ranked, selected)].mean(axis=1)
            gains = relevance[candidates[ranked]] - red
            best_offset = int(np.argmax(gains))
            selected.append(ranked[best_offset])
            remaining.remove(ranked[best_offset])
        support = candidates[np.asarray(selected, dtype=int)]
        self.support_ = np.sort(support)
        self.scores_ = relevance
        self.n_features_in_ = n_features
        self.mutual_information_ = relevance
        return self


class LassoSelector(_TopKSelector):
    """L1-regularized Logistic Regression selector ranking top-k weights."""

    def __init__(self, top_k: int = 50, C: float = 1.0, random_state: int = 42):
        self.top_k = top_k
        self.C = C
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> LassoSelector:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_features = X.shape[1]
        k = min(int(self.top_k), n_features)

        scaler = StandardScaler()
        Z = scaler.fit_transform(X)

        clf = LogisticRegression(
            l1_ratio=1.0,
            solver="saga",
            C=float(self.C),
            class_weight="balanced",
            random_state=self.random_state,
            max_iter=2000,
            tol=1e-2,
        )
        clf.fit(Z, y)
        weights = np.max(np.abs(clf.coef_), axis=0)
        self._set_support(weights, n_features)
        return self


class ReliefFSelector(_TopKSelector):
    """Multiclass ReliefF-style selector using fold-local nearest neighbors."""

    def __init__(self, top_k: int = 50, n_neighbors: int = 10):
        self.top_k = top_k
        self.n_neighbors = n_neighbors

    def fit(self, X: Any, y: Any) -> ReliefFSelector:
        from sklearn.metrics import pairwise_distances

        X = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        priors = dict(zip(classes, counts / counts.sum()))
        distances = pairwise_distances(X, metric="manhattan")
        scores = np.zeros(X.shape[1], dtype=float)
        for i, label in enumerate(y):
            same = np.flatnonzero(y == label)
            same = same[same != i]
            hits = same[np.argsort(distances[i, same])[: self.n_neighbors]]
            if len(hits):
                scores -= np.abs(X[i] - X[hits]).mean(axis=0) / max(len(y), 1)
            for other in classes:
                if other == label:
                    continue
                different = np.flatnonzero(y == other)
                misses = different[np.argsort(distances[i, different])[: self.n_neighbors]]
                weight = priors[other] / max(1.0 - priors[label], 1e-12)
                if len(misses):
                    scores += weight * np.abs(X[i] - X[misses]).mean(axis=0) / max(len(y), 1)
        self._set_support(scores, X.shape[1])
        return self


class SVMRFESelector(_TopKSelector):
    """Linear SVM recursive feature elimination, fit only on supplied training rows."""

    def __init__(self, top_k: int = 50, C: float = 1.0, step: float = 0.2):
        self.top_k = top_k
        self.C = C
        self.step = step

    def fit(self, X: Any, y: Any) -> SVMRFESelector:
        X = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        n_features = X.shape[1]
        estimator = SVC(kernel="linear", C=self.C, class_weight="balanced")
        rfe = RFE(estimator, n_features_to_select=min(int(self.top_k), n_features), step=self.step)
        rfe.fit(X, y)
        self.ranking_ = rfe.ranking_
        self._set_support(-self.ranking_.astype(float), n_features)
        return self


class ElasticNetSelector(_TopKSelector):
    """Rank features by elastic-net logistic-regression coefficient magnitude.

    ``converged_`` and ``n_iter_`` expose fold-local solver status. If fewer
    than ``top_k`` coefficients are nonzero, zero-weight features fill the
    remaining slots in original feature order (stable ties).
    """

    def __init__(self, top_k: int = 50, C: float = 1.0, l1_ratio: float = 0.5, random_state: int = 42):
        self.top_k = top_k
        self.C = C
        self.l1_ratio = l1_ratio
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> ElasticNetSelector:
        X = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        clf = LogisticRegression(solver="saga", l1_ratio=self.l1_ratio,
                                 C=self.C, class_weight="balanced", max_iter=2000,
                                 tol=1e-2, random_state=self.random_state)
        clf.fit(X, y)
        self.estimator_ = clf
        self.n_iter_ = np.asarray(clf.n_iter_, dtype=int).copy()
        self.converged_ = bool(np.all(self.n_iter_ < clf.max_iter))
        coefficient_scores = np.max(np.abs(clf.coef_), axis=0)
        self.nonzero_coefficient_count_ = int(np.count_nonzero(coefficient_scores))
        self.zero_coefficient_count_ = int(coefficient_scores.size - self.nonzero_coefficient_count_)
        self._set_support(coefficient_scores, X.shape[1])
        return self


class RandomForestImportanceSelector(_TopKSelector):
    """Rank features by fold-local random-forest impurity importance."""

    def __init__(self, top_k: int = 50, n_estimators: int = 100, random_state: int = 42,
                 min_samples_leaf: int = 1):
        self.top_k = top_k
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: Any, y: Any) -> RandomForestImportanceSelector:
        clf = RandomForestClassifier(n_estimators=self.n_estimators, class_weight="balanced",
                                     random_state=self.random_state,
                                     min_samples_leaf=self.min_samples_leaf, n_jobs=1)
        clf.fit(np.asarray(X, dtype=float), y)
        self.estimator_ = clf
        self._set_support(clf.feature_importances_, X.shape[1])
        return self


class PairwiseGraphSelector(_TopKSelector):
    """Feature selector using gene co-membership adjacency instead of hyperedges.

    It propagates fold-local ANOVA relevance over normalized pairwise adjacency
    A = H H^T, a graph reduction of the pathway co-membership structure.
    """

    def __init__(self, H: Any, top_k: int = 50, graph_weight: float = 0.4):
        self.H = H
        self.top_k = top_k
        self.graph_weight = graph_weight

    def fit(self, X: Any, y: Any) -> PairwiseGraphSelector:
        X = np.asarray(X, dtype=float)
        H = sparse.csr_matrix(self.H, dtype=float)
        if H.shape[0] != X.shape[1]:
            raise ValueError("H rows must match the input feature count")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            relevance, _ = f_classif(X, y)
        relevance = np.nan_to_num(relevance, nan=0.0, posinf=0.0, neginf=0.0)
        max_relevance = relevance.max()
        relevance = relevance / max_relevance if max_relevance > 0 else relevance
        adjacency = (H @ H.T).tocsr()
        adjacency.setdiag(0)
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        inv_degree = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
        propagated = inv_degree * (adjacency @ relevance)
        max_propagated = propagated.max()
        propagated = propagated / max_propagated if max_propagated > 0 else propagated
        weight = float(self.graph_weight)
        self.adjacency_ = adjacency
        self.no_pathway_evidence_ = np.flatnonzero(degree == 0)
        combined = (1.0 - weight) * relevance + weight * propagated
        combined[degree == 0] = relevance[degree == 0]
        self._set_support(combined, X.shape[1])
        return self


class PathwayGroupLassoSelector(_TopKSelector):
    """Multinomial logistic selector with an overlapping pathway group penalty.

    Each KEGG pathway is a group of feature rows in the coefficient matrix.
    Overlapping memberships are retained and therefore contribute to every
    applicable group norm. Features with no pathway annotation form singleton
    groups. A small smooth approximation to the group norm permits L-BFGS
    optimization without requiring an additional package.
    """

    def __init__(self, H: Any, top_k: int = 50, group_penalty: float = 0.05,
                 max_iter: int = 300, tolerance: float = 1e-6):
        self.H = H
        self.top_k = top_k
        self.group_penalty = group_penalty
        self.max_iter = max_iter
        self.tolerance = tolerance

    def fit(self, X: Any, y: Any) -> PathwayGroupLassoSelector:
        X = StandardScaler().fit_transform(np.asarray(X, dtype=float))
        y = np.asarray(y)
        classes, y_code = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Pathway group lasso requires at least two classes")
        H = sparse.csc_matrix(self.H)
        if H.shape[0] != X.shape[1]:
            raise ValueError("H rows must match the input feature count")
        groups = [H.indices[H.indptr[j]:H.indptr[j + 1]] for j in range(H.shape[1])]
        covered = np.unique(np.concatenate([g for g in groups if len(g)])) if any(len(g) for g in groups) else np.empty(0, dtype=int)
        groups = [g.astype(int) for g in groups if len(g)]
        groups.extend(np.asarray([i], dtype=int) for i in np.setdiff1d(np.arange(X.shape[1]), covered))
        n, p = X.shape
        c = len(classes)
        Y = np.eye(c)[y_code]

        def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
            coef = flat[:p * c].reshape(p, c)
            intercept = flat[p * c:]
            logits = X @ coef + intercept
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(np.maximum(probs[np.arange(n), y_code], 1e-15)).mean()
            grad_logits = (probs - Y) / n
            grad_coef = X.T @ grad_logits
            grad_intercept = grad_logits.sum(axis=0)
            penalty = 0.0
            epsilon = 1e-8
            for group in groups:
                block = coef[group]
                norm = np.sqrt(np.sum(block * block) + epsilon)
                penalty += norm
                grad_coef[group] += float(self.group_penalty) * block / norm
            value = loss + float(self.group_penalty) * penalty
            return value, np.concatenate([grad_coef.ravel(), grad_intercept])

        result = minimize(objective, np.zeros(p * c + c), method="L-BFGS-B", jac=True,
                          options={"maxiter": int(self.max_iter), "ftol": float(self.tolerance)})
        coef = result.x[:p * c].reshape(p, c)
        self.classes_ = classes
        self.coef_ = coef.T
        self.intercept_ = result.x[p * c:]
        self.optimization_success_ = bool(result.success)
        self.optimization_message_ = str(result.message)
        self.group_count_ = len(groups)
        self._set_support(np.linalg.norm(coef, axis=1), p)
        return self


class GeneSymbolLLMSelector(_TopKSelector):
    """LLM-Select-style scorer that sends gene symbols only to an injected scorer.

    ``scorer`` receives a sequence of symbols (never expression values or labels)
    and returns one score per input feature. Model/provider wiring is injected by
    the caller so this class does not silently call an external service.
    """

    def __init__(self, gene_symbols: Sequence[str], scorer: Callable[[Sequence[str]], Sequence[float]], top_k: int = 50):
        self.gene_symbols = gene_symbols
        self.scorer = scorer
        self.top_k = top_k

    def fit(self, X: Any, y: Any = None) -> GeneSymbolLLMSelector:
        if X is not None and np.asarray(X).ndim == 2 and len(self.gene_symbols) != np.asarray(X).shape[1]:
            raise ValueError("gene_symbols must match the input feature count")
        symbols = tuple(str(symbol) for symbol in self.gene_symbols)
        if any(not symbol.strip() for symbol in symbols):
            raise ValueError("LLM-Select requires a gene symbol for every candidate feature")
        scores = np.asarray(self.scorer(symbols), dtype=float)
        if scores.shape != (len(symbols),) or not np.isfinite(scores).all():
            raise ValueError("scorer must return one finite numeric score per gene symbol")
        self._set_support(scores, len(symbols))
        return self


class PromptedGeneSymbolScorer:
    """Batched prompt adapter that sends gene symbols and nothing else.

    ``invoke`` is a caller-supplied model function accepting one JSON prompt and
    returning a JSON object/string with ``scores`` entries containing integer
    ``index`` and numeric ``score`` fields. No expression values, labels,
    metadata profiles, or probe measurements are available to this adapter.
    """

    def __init__(self, invoke: Callable[[str], Any], batch_size: int = 40):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.invoke = invoke
        self.batch_size = batch_size
        self._score_cache: dict[tuple[str, ...], np.ndarray] = {}

    def __sklearn_clone__(self) -> PromptedGeneSymbolScorer:
        """Share the deterministic local scoring adapter and its request cache."""
        return self

    def __call__(self, gene_symbols: Sequence[str]) -> np.ndarray:
        symbols = [str(symbol).strip() for symbol in gene_symbols]
        if any(not symbol for symbol in symbols):
            raise ValueError("every input feature must have a verified gene symbol")
        cache_key = tuple(symbols)
        if cache_key in self._score_cache:
            return self._score_cache[cache_key].copy()
        scores = np.empty(len(symbols), dtype=float)
        for start in range(0, len(symbols), self.batch_size):
            batch = symbols[start : start + self.batch_size]
            prompt = json.dumps({
                "task": (
                    "Score each gene symbol from 0 to 1 for general biological "
                    "relevance to cancer biology. Use only the "
                    "provided gene symbols and prior knowledge; return a low "
                    "score when uncertain. Do not infer sample labels."
                ),
                "items": [
                    {"index": start + i, "gene_symbol": symbol}
                    for i, symbol in enumerate(batch)
                ],
                "response_schema": {"scores": [{"index": "integer", "score": "number 0..1"}]},
            }, separators=(",", ":"))
            response = self.invoke(prompt)
            result = json.loads(response) if isinstance(response, str) else response
            if not isinstance(result, dict) or not isinstance(result.get("scores"), list):
                raise ValueError("model response must be a JSON object with a scores list")
            expected = set(range(start, start + len(batch)))
            observed: dict[int, float] = {}
            for item in result["scores"]:
                if not isinstance(item, dict) or set(item) != {"index", "score"}:
                    raise ValueError("each score item must contain only index and score")
                index = item["index"]
                score = float(item["score"])
                if type(index) is not int or index not in expected or index in observed:
                    raise ValueError("model returned a duplicate or unexpected feature index")
                if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError("model scores must be finite values between 0 and 1")
                observed[index] = score
            if set(observed) != expected:
                raise ValueError("model response omitted one or more gene symbols")
            for index, score in observed.items():
                scores[index] = score
        self._score_cache[cache_key] = scores.copy()
        return scores


class OllamaGeneSymbolScorer(PromptedGeneSymbolScorer):
    """Local Ollama backend for symbol-only scoring through its HTTP API.

    No data matrix, sample label, or dataset name enters the prompt. The backend
    must be running locally and the requested model must already be available.
    """

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434",
                 batch_size: int = 40, timeout: float = 120.0):
        import requests

        if not model.strip():
            raise ValueError("Ollama model name cannot be empty")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        def invoke(prompt: str) -> Any:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False,
                      "format": "json", "options": {"temperature": 0}},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload.get("response"), str):
                raise ValueError("Ollama response did not include generated JSON text")
            return payload["response"]

        super().__init__(invoke=invoke, batch_size=batch_size)
