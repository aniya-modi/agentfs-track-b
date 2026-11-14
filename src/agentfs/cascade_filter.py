"""Two-stage univariate cascade + Model-X Knockoff FDR filter."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler

try:
    from knockpy import KnockoffFilter
except ImportError as exc:  # pragma: no cover
    KnockoffFilter = None
    _KNOCKPY_IMPORT_ERROR = exc


class TwoStageKnockoffFilter(BaseEstimator, TransformerMixin):
    """Stage 1 univariate screening (ANOVA/MI) + Stage 2 Knockoff FDR control."""

    def __init__(
        self,
        fdr: float = 0.10,
        stage1_k: int = 200,
        screening_method: Literal["anova", "mi"] = "anova",
        min_features: int = 10,
        random_state: int = 42,
    ):
        self.fdr = fdr
        self.stage1_k = stage1_k
        self.screening_method = screening_method
        self.min_features = min_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> TwoStageKnockoffFilter:
        if KnockoffFilter is None:
            raise ImportError(
                "knockpy is required for TwoStageKnockoffFilter. Install with `pip install knockpy`."
            ) from _KNOCKPY_IMPORT_ERROR

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        n_samples, n_features = X_arr.shape

        # Stage 1: Univariate screening (ANOVA F-test or Mutual Information)
        k1 = min(int(self.stage1_k), n_features)
        if self.screening_method == "mi":
            score_fn = lambda A, b: mutual_info_classif(A, b, random_state=self.random_state)
        else:
            score_fn = f_classif

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            screener = SelectKBest(score_func=score_fn, k=k1)
            X_screened = screener.fit_transform(X_arr, y_arr)

        stage1_indices = screener.get_support(indices=True)

        # Stage 2: Model-X Knockoff filter on standardized Stage-1 candidates
        Z = StandardScaler().fit_transform(X_screened)
        kfilter = KnockoffFilter(fstat="lasso", ksampler="gaussian")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rejections = kfilter.forward(X=Z, y=y_arr, fdr=float(self.fdr))

        selected_local = np.where(np.asarray(rejections, dtype=bool))[0]

        # Safeguard: if knockoffs are overly conservative on tiny sample sizes (n << p),
        # retain top-W knockoff statistic features up to min_features so downstream steps run.
        min_k = min(int(self.min_features), k1)
        if len(selected_local) < min_k:
            w_stats = np.asarray(getattr(kfilter, "W", np.zeros(k1)), dtype=float)
            selected_local = np.argsort(-w_stats, kind="mergesort")[:min_k]

        self.support_ = np.sort(stage1_indices[selected_local])
        self.n_features_in_ = n_features
        self.stage1_support_ = stage1_indices
        self.knockoff_w_ = getattr(kfilter, "W", None)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask
