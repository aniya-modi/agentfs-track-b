"""Tests for held-out-group nested evaluation."""

import numpy as np
import pytest
from sklearn.feature_selection import SelectKBest, f_classif

from agentfs.evaluation import run_leave_one_group_out_nested_cv


def test_leave_one_group_out_keeps_each_held_out_group_out_of_training():
    rng = np.random.default_rng(12)
    y = np.tile(np.array([0, 1] * 10), 2)
    groups = np.repeat(["site_a", "site_b"], 20)
    X = rng.normal(size=(40, 12))
    X[:, 0] += 2.0 * y

    result = run_leave_one_group_out_nested_cv(
        X,
        y,
        groups,
        selector_factory=lambda: SelectKBest(score_func=f_classif, k=3),
        param_grid={"selector__k": [3], "classifier__C": [0.1, 1.0]},
        inner_splits=2,
    )

    assert result["evaluation"] == "leave_one_group_out_nested_cv"
    assert result["group_count"] == 2
    assert len(result["groups"]) == 2
    for group_result in result["groups"]:
        assert group_result["n_train"] == 20
        assert group_result["n_test"] == 20
        assert group_result["held_out_group"] not in group_result["train_groups"]
        assert len(group_result["selected_indices"]) == 3
        assert group_result["balanced_accuracy"] > 0.8


def test_leave_one_group_out_rejects_missing_classes_in_a_site():
    X = np.arange(48, dtype=float).reshape(12, 4)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    groups = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)

    with pytest.raises(ValueError, match="lacks at least one target class"):
        run_leave_one_group_out_nested_cv(
            X,
            y,
            groups,
            selector_factory=lambda: SelectKBest(score_func=f_classif, k=2),
            param_grid={"selector__k": [2]},
            inner_splits=2,
        )
