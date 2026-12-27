"""In-process cache of fold-local selector supports for classifier C searches.

Keys include the complete training matrix, labels and selector parameters.
Only support indices are cached. No test data or fitted classifiers are cached.
"""
from collections import OrderedDict
import hashlib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from joblib import hash as object_hash

_SUPPORTS = OrderedDict()


class CachedSupportSelector(BaseEstimator, TransformerMixin):
    def __init__(self, selector):
        self.selector = selector

    def fit(self, X, y):
        X = np.ascontiguousarray(X)
        y = np.asarray(y)
        h = hashlib.sha256()
        h.update(str((X.shape, X.dtype.str, y.shape, y.dtype.str)).encode())
        h.update(X.tobytes())
        h.update(y.tobytes() if y.dtype.kind not in "OU" else repr(y.tolist()).encode())
        key = (object_hash(self.selector), h.hexdigest())
        if key in _SUPPORTS:
            support = _SUPPORTS.pop(key)
        else:
            fitted = clone(self.selector).fit(X, y)
            support = np.asarray(fitted.get_support(indices=True), dtype=int)
        _SUPPORTS[key] = support
        while len(_SUPPORTS) > 64:
            _SUPPORTS.popitem(last=False)
        self.support_ = support.copy()
        self.n_features_in_ = X.shape[1]
        self.scores_ = np.zeros(self.n_features_in_)
        self.scores_[self.support_] = 1.0
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices=False):
        if indices:
            return self.support_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.support_] = True
        return mask
