"""Exploratory variance screen followed by a Model-X Knockoff filter.

The variance screen is computed from the same feature matrix passed to Knockpy.
Therefore, the nominal Knockoff FDR target does not establish an end-to-end FDR
guarantee for this two-stage procedure.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

try:
    from knockpy import KnockoffFilter
except ImportError as exc:  # pragma: no cover
    KnockoffFilter = None
    _KNOCKPY_IMPORT_ERROR = exc


class TwoStageKnockoffFilter(BaseEstimator, TransformerMixin):
    """Same-data variance screen + Knockoff filter for exploratory feature selection.

    ``fdr`` is the nominal target passed to Knockpy. Because candidate screening
    is based on the same observed feature matrix, this class does not claim
    end-to-end FDR control at that target.
    """

    def __init__(
        self,
        fdr: float = 0.10,
        stage1_k: int = 200,
        min_features: int = 10,
        screen_fraction: float = 0.0,
        random_state: int = 42,
    ):
        self.fdr = fdr
        self.stage1_k = stage1_k
        self.min_features = min_features
        self.screen_fraction = screen_fraction
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> TwoStageKnockoffFilter:
        if KnockoffFilter is None:
            raise ImportError(
                "knockpy is required for TwoStageKnockoffFilter. Install with `pip install knockpy`."
            ) from _KNOCKPY_IMPORT_ERROR

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        _, n_features = X_arr.shape

        if not 0.0 <= float(self.screen_fraction) < 1.0:
            raise ValueError("screen_fraction must be in [0, 1)")
        if X_arr.shape[0] < 4:
            raise ValueError("At least four observations are required")

        # When enabled, variance ranking uses rows held apart from the rows used
        # for knockoff construction and testing. This avoids selecting candidates
        # from the same realized X rows, though it cannot fix misspecified X models.
        if self.screen_fraction > 0:
            from sklearn.model_selection import train_test_split

            all_rows = np.arange(X_arr.shape[0])
            screen_rows, inference_rows = train_test_split(
                all_rows, test_size=1.0 - float(self.screen_fraction),
                random_state=self.random_state, stratify=y_arr,
            )
            if len(screen_rows) < 2 or len(inference_rows) < 3:
                raise ValueError("Independent screening needs at least 2 screen and 3 inference rows")
            X_for_screen = X_arr[screen_rows]
            X_for_knockoff = X_arr[inference_rows]
            y_for_knockoff = y_arr[inference_rows]
        else:
            screen_rows = np.arange(X_arr.shape[0])
            inference_rows = np.arange(X_arr.shape[0])
            X_for_screen = X_arr
            X_for_knockoff = X_arr
            y_for_knockoff = y_arr

        # Stage 1: unsupervised top-variance screen. This uses X only, but it is
        # computed on the same rows later passed to Knockpy, so it is exploratory.
        k1 = min(int(self.stage1_k), n_features)
        variances = np.nanvar(X_for_screen, axis=0)
        variances = np.where(np.isfinite(variances), variances, -np.inf)
        stage1_indices = np.argsort(-variances, kind="mergesort")[:k1]
        X_screened = X_arr[:, stage1_indices]

        # Stage 2: Model-X Knockoff filter on standardized Stage-1 candidates
        Z = StandardScaler().fit_transform(X_for_knockoff[:, stage1_indices])
        kfilter = KnockoffFilter(fstat="lasso", ksampler="gaussian")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rejections = kfilter.forward(X=Z, y=y_for_knockoff, fdr=float(self.fdr))

        selected_local = np.where(np.asarray(rejections, dtype=bool))[0]
        fallback_local = np.empty(0, dtype=int)

        # Keep any minimum-size additions separate from the raw Knockoff rejections.
        min_k = min(int(self.min_features), k1)
        if len(selected_local) < min_k:
            w_stats = np.asarray(getattr(kfilter, "W", np.zeros(k1)), dtype=float)
            ranked_local = np.argsort(-w_stats, kind="mergesort")
            non_rejected_local = ranked_local[~np.isin(ranked_local, selected_local)]
            n_fallback = min_k - len(selected_local)
            fallback_local = non_rejected_local[:n_fallback]

        self.support_ = np.sort(stage1_indices[selected_local])
        self.fallback_support_ = np.sort(stage1_indices[fallback_local])
        self.n_features_in_ = n_features
        self.stage1_support_ = stage1_indices
        self.screening_rows_ = np.asarray(screen_rows, dtype=int)
        self.inference_rows_ = np.asarray(inference_rows, dtype=int)
        self.independent_screening_ = bool(self.screen_fraction > 0)
        self.formal_fdr_claim_ = False
        self.fdr_limitations_ = (
            "Independent screening removes same-row candidate selection when enabled, "
            "but this implementation uses an estimated Gaussian model-X sampler; "
            "formal FDR depends on correct model-X sampling and assumptions."
        )
        self.knockoff_rejections_ = np.asarray(rejections, dtype=bool)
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
