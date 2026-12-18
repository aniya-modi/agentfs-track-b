"""Regression checks for Phase 3 integration and marginal rewards."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agentfs.diminishing_coverage import _coverage_gain
from agentfs.evaluation import gene_level_pathway_metrics


def test_unselected_pathways_remain_in_denominator():
    result = gene_level_pathway_metrics(
        ["a", "b", "c"],
        [0, 1],
        {"a": ["X"], "b": ["X"], "c": ["Y"]},
        {"X": {"p1"}, "Y": {"p2"}, "Z": {"p3"}},
    )
    assert (result["c1"], result["c2"]) == (0.5, 0)


@pytest.mark.parametrize("variant", ["m6a", "m6b", "m6c"])
def test_sparse_matches_dense(variant):
    rng = np.random.default_rng(41)
    H = sparse.csr_matrix(rng.random((80, 31)) < 0.12)
    c, w = rng.random(31), rng.random(31)
    a = np.ones(80) if variant == "m6a" else rng.random(80)

    def f(x):
        return (np.minimum(1, x) if variant == "m6b" else np.log1p(x)) * w

    dense = np.asarray(H.multiply(f(c + a[:, None]) - f(c)).sum(axis=1)).ravel()
    np.testing.assert_allclose(_coverage_gain(H, c, w, a, variant), dense, atol=1e-14)


def test_phase3_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/reference/golub_hu6800.csv.gz").is_file():
        pytest.skip("Requires the Golub reference bundle")
    subprocess.run(
        [
            sys.executable,
            "examples/ablation_feature_selectors.py",
            "--n-splits",
            "2",
            "--n-repeats",
            "1",
            "--inner-splits",
            "2",
            "--lambda-values",
            "0",
            "--m6-lambda-values",
            "0",
            "0.5",
            "--randomization-seeds",
            "42",
            "--p1-k-values",
            "50",
            "--p1-weightings",
            "sqrt",
            "--n-jobs",
            "1",
            "--results-dir",
            str(tmp_path),
        ],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
        check=True,
        stdout=subprocess.DEVNULL,
    )
    df = pd.read_csv(tmp_path / "m6_summary.csv")
    assert len(df) == 12 and df["Gene C1"].between(0, 1).all()
    assert df.Method.str.contains("random_seed42").sum() == 2
    assert len(list((tmp_path / "folds").glob("*.csv"))) == 12
