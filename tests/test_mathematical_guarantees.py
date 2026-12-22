"""Independent dense objective versus AgentFS sparse greedy implementation."""
from itertools import combinations
import numpy as np
import pytest
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif
from agentfs.diminishing_coverage import (
    DiminishingCoverageSelector, diminishing_coverage_greedy,
)

TOL = 1e-10


def reference(H, r, variant, lam):
    """Evaluate whole panels without calling production scoring helpers."""
    H = np.asarray(H, float)
    w = np.array([1 / np.sqrt(n) if n else 0 for n in H.sum(axis=0)])
    a = np.ones(len(r)) if variant == 'm6a' else 1 / np.sqrt(H.sum(axis=1).clip(min=1))

    def coverage(S):
        ids = sorted(S)
        z = (H[ids] * a[ids, None]).sum(axis=0)
        return float(w @ (np.minimum(z, 1) if variant == 'm6b' else np.log1p(z)))

    scale = 1 / (max(coverage([i]) for i in range(len(r))) or 1)
    return lambda S: sum(r[i] for i in S) + lam * scale * coverage(S), scale


def instance(seed):
    rng = np.random.default_rng(seed)
    H = rng.random((10, 5)) < 0.42
    H[0] = False
    H[1] = True
    return H, rng.random(10)


def check_trace(result, f, scale, n, k):
    S = set()
    assert result['normalization_scale'] == pytest.approx(scale, abs=TOL, rel=0)
    assert len(result['history']) == len(result['selected_indices']) == k
    for i, step in zip(result['selected_indices'], result['history']):
        assert i == step['gene_index'] and i in set(range(n)) - S
        gains = {j: f(S | {j}) - f(S) for j in set(range(n)) - S}
        assert gains[i] >= max(gains.values()) - TOL
        assert abs(gains[i] - step['marginal_gain']) < TOL
        S.add(i)
    assert abs(result['objective'] - f(S)) < TOL
    return S


@pytest.mark.parametrize('variant', ['m6a', 'm6b', 'm6c'])
@pytest.mark.parametrize('seed', [7, 42, 2026])
def test_exhaustive(variant, seed):
    H, r = instance(seed)
    n, k = len(r), 3
    f, scale = reference(H, r, variant, 0.5)
    V = set(range(n))
    F = {frozenset(S): f(S) for size in range(n+1)
         for S in combinations(range(n), size)}
    assert F[frozenset()] == 0
    # Single-element extensions imply the general inequality by chaining.
    for S, value in F.items():
        for i in V - S:
            assert F[S | {i}] >= value - TOL
        for i, j in combinations(V - S, 2):
            assert F[S | {i}] + F[S | {j}] >= value + F[S | {i, j}] - TOL
    result = diminishing_coverage_greedy(
        r, sparse.csr_matrix(H), k, variant=variant, lambda_c=0.5,
        weighting='sqrt', coverage_normalization='max_initial')
    chosen = check_trace(result, f, scale, n, k)
    opt = max(value for S, value in F.items() if len(S) <= k)
    assert f(chosen) + TOL >= (1 - (1 - 1/k)**k) * opt


@pytest.mark.parametrize('lam,empty', [(0, False), (0.5, True)])
def test_relevance_and_ties(lam, empty):
    H, r = instance(42)
    if empty:
        H[:] = False
    r[:] = 0.25
    out = diminishing_coverage_greedy(r, H, 10, variant='m6b', lambda_c=lam,
                                      coverage_normalization='max_initial')
    np.testing.assert_array_equal(out['selected_indices'], np.arange(10))
    check_trace(out, *reference(H, r, 'm6b', lam), 10, 10)


@pytest.mark.parametrize('bad', ['negative_r', 'negative_lambda', 'negative_H', 'nan'])
def test_invalid(bad):
    H, r = instance(7)
    H = H.astype(float)
    if bad == 'negative_H':
        H[0, 0] = -1
    if bad in ('nan', 'negative_r'):
        r[3] = np.nan if bad == 'nan' else -0.2
    with pytest.raises(ValueError):
        diminishing_coverage_greedy(r, H, 3, variant='m6b',
                                    lambda_c=-1 if bad == 'negative_lambda' else 0.5)


def test_m6b_estimator_budget_50():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 64))
    y = np.repeat(['A', 'B'], 20)
    H = rng.random((64, 21)) < 0.2
    H[:, -1] = False
    r = (rankdata(f_classif(X, y)[0]) - 1) / 63
    model = DiminishingCoverageSelector(H=sparse.csr_matrix(H), top_k=50,
        variant='m6b', lambda_c=0.5, weighting='sqrt', coverage_normalization='max_initial')
    model.fit(X, y)
    np.testing.assert_allclose(model.scores_, r)
    S = check_trace(model.raw_scores_, *reference(H, r, 'm6b', 0.5), 64, 50)
    np.testing.assert_array_equal(model.transform(X), X[:, sorted(S)])
