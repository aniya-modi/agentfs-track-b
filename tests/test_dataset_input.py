"""Tests for dataset input validation and label alignment."""

import pandas as pd
import pytest

from agentfs.dataset_input import load_expression_dataset


def test_load_embedded_labels_and_report_row_order_mode(tmp_path):
    path = tmp_path / "expression.csv"
    pd.DataFrame(
        {
            "probe_a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "probe_b": [3.0, 2.0, 1.0, 6.0, 5.0, 4.0],
            "target": ["A", "A", "A", "B", "B", "B"],
        }
    ).to_csv(path, index=False)

    expression, labels, report = load_expression_dataset(path)

    assert list(expression.columns) == ["probe_a", "probe_b"]
    assert expression.shape == (6, 2)
    assert labels.tolist() == ["A", "A", "A", "B", "B", "B"]
    assert expression.index.equals(labels.index)
    assert report.sample_id_mode == "row_order_implicit"
    assert report.class_counts == {"A": 3, "B": 3}
    assert report.class_imbalance_ratio == 1.0
    assert report.orientation == "samples_by_features"
    assert report.warnings


def test_load_tsv_and_join_separate_labels_by_sample_id(tmp_path):
    expression_path = tmp_path / "expression.tsv"
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame(
        {
            "sample": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "probe_a": [1, 2, 3, 4, 5, 6],
            "probe_b": [6, 5, 4, 3, 2, 1],
        }
    ).to_csv(expression_path, sep="\t", index=False)
    pd.DataFrame(
        {
            "sample": ["s6", "s1", "s3", "s2", "s5", "s4"],
            "group": ["B", "A", "A", "A", "B", "B"],
        }
    ).to_csv(labels_path, index=False)

    expression, labels, report = load_expression_dataset(
        expression_path,
        label_column="group",
        sample_id_column="sample",
        labels_path=labels_path,
        outer_splits=3,
        inner_splits=2,
    )

    assert expression.index.tolist() == ["s1", "s2", "s3", "s4", "s5", "s6"]
    assert labels.index.tolist() == expression.index.tolist()
    assert labels.tolist() == ["A", "A", "A", "B", "B", "B"]
    assert report.sample_id_mode == "joined_by_id"


def test_expression_range_is_reported_and_declared_bounds_are_enforced(tmp_path):
    expression_path = tmp_path / "expression.csv"
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame({
        "sample": [f"s{i}" for i in range(8)],
        "probe_a": list(range(8)),
        "probe_b": [10 - i for i in range(8)],
    }).to_csv(expression_path, index=False)
    pd.DataFrame({
        "sample": [f"s{i}" for i in range(8)],
        "label": ["A"] * 4 + ["B"] * 4,
    }).to_csv(labels_path, index=False)

    _, _, report = load_expression_dataset(
        expression_path,
        label_column="label",
        sample_id_column="sample",
        labels_path=labels_path,
        labels_id_column="sample",
        expected_expression_minimum=0,
        expected_expression_maximum=10,
        outer_splits=2,
        inner_splits=2,
    )

    assert report.minimum_expression_value == 0
    assert report.maximum_expression_value == 10
    assert report.expected_expression_minimum == 0
    assert report.expected_expression_maximum == 10

    with pytest.raises(ValueError, match="below the declared lower bound"):
        load_expression_dataset(
            expression_path,
            label_column="label",
            sample_id_column="sample",
            labels_path=labels_path,
            labels_id_column="sample",
            expected_expression_minimum=1,
            outer_splits=2,
            inner_splits=2,
        )


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            {"probe": [1, 2, 3, 4, 5, 6], "target": ["A", "A", "A", "B", "B", None]},
            "missing labels",
        ),
        (
            {"probe": [1, 2, None, 4, 5, 6], "target": ["A", "A", "A", "B", "B", "B"]},
            "missing values",
        ),
        (
            {"GENE_1": [1, 2, 3, 4, 5, 6], "target": ["A", "A", "A", "B", "B", "B"]},
            "placeholders",
        ),
        (
            {"probe": [1, 2, 3, 4, 5, 6], "target": ["A", "A", "A", "A", "A", "B"]},
            "not feasible",
        ),
    ],
)
def test_reject_invalid_expression_inputs(tmp_path, table, message):
    path = tmp_path / "invalid.csv"
    pd.DataFrame(table).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_expression_dataset(path, outer_splits=3, inner_splits=2)


def test_reject_mismatched_separate_label_ids(tmp_path):
    expression_path = tmp_path / "expression.csv"
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame(
        {
            "sample": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "probe": [1, 2, 3, 4, 5, 6],
        }
    ).to_csv(expression_path, index=False)
    pd.DataFrame(
        {"sample": ["s1", "s2", "s3", "s4", "s5", "other"], "target": ["A"] * 3 + ["B"] * 3}
    ).to_csv(labels_path, index=False)

    with pytest.raises(ValueError, match="must match exactly"):
        load_expression_dataset(
            expression_path,
            sample_id_column="sample",
            labels_path=labels_path,
        )


def test_reject_duplicate_raw_feature_headers(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("probe,probe,target\n1,2,A\n3,4,A\n5,6,A\n7,8,B\n9,10,B\n11,12,B\n")

    with pytest.raises(ValueError, match="duplicate column names"):
        load_expression_dataset(path)
