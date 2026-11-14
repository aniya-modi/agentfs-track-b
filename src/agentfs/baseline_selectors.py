"""Leak-free baseline feature selectors (mRMR and L1-LASSO) for microarray CV."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class MRMRSelector(BaseEstimator, TransformerMixin):
    """Minimum Redundancy Maximum Relevance (mRMR) feature selector.

    Greedily selects ``top_k`` features maximizing:
        norm_F_score(f, y) - (1 / |S|) * sum_{s in S} |corr(f, s)|
    """

    def __init__(self, top_k: int = 50, candidate_pool: int = 500):
        self.top_k = top_k
        self.candidate_pool = candidate_pool

    def fit(self, X: Any, y: Any) -> MRMRSelector:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_features = X.shape[1]
        k = min(int(self.top_k), n_features)
        pool_size = min(n_features, max(k, int(self.candidate_pool)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f_scores, _ = f_classif(X, y)
        f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=1e12, neginf=0.0)

        max_f = np.max(f_scores)
        norm_relevance = f_scores / max_f if max_f > 0 else np.zeros_like(f_scores)

        candidates = np.argsort(-norm_relevance, kind="mergesort")[:pool_size]
        X_cand = X[:, candidates]
        corr = np.corrcoef(X_cand, rowvar=False)
        if np.ndim(corr) == 0:
            corr = np.array([[1.0]])
        abs_corr = np.nan_to_num(np.abs(corr), nan=0.0)

        selected_local: list[int] = [0]
        remaining = list(range(1, pool_size))

        while remaining and len(selected_local) < k:
            rel = norm_relevance[candidates[remaining]]
            red = np.mean(abs_corr[np.ix_(remaining, selected_local)], axis=1)
            scores = rel - red
            best_pos = int(np.argmax(scores))
            selected_local.append(remaining.pop(best_pos))

        self.support_ = np.sort(candidates[np.asarray(selected_local, dtype=int)])
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask


class LassoSelector(BaseEstimator, TransformerMixin):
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
            solver="liblinear",
            C=float(self.C),
            class_weight="balanced",
            random_state=self.random_state,
            max_iter=1000,
        )
        clf.fit(Z, y)
        weights = np.max(np.abs(clf.coef_), axis=0)
        self.support_ = np.sort(np.argsort(-weights, kind="mergesort")[:k])
        self.n_features_in_ = n_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask
