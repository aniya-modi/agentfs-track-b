"""Tests for converting GEO Series Matrix tables into the local contract."""

import gzip
import json

import pytest

from agentfs.dataset_input import load_expression_dataset
from agentfs.geo_series import (
    GeoSeriesMatrixError,
    load_geo_series_matrix,
    write_prepared_geo_series,
)


def _write_matrix(path, *, platform="GPL570", second_label="breast cancer"):
    sample_ids = [f"GSM{index}" for index in range(1, 9)]
    tissue_labels = ["normal breast"] * 4 + ["breast cancer"] * 4
    if second_label != "breast cancer":
        tissue_labels[4] = second_label
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        stream.write(f'!Series_platform_id\t"{platform}"\n')
        stream.write("!Sample_geo_accession\t" + "\t".join(f'"{item}"' for item in sample_ids) + "\n")
        stream.write("!Sample_data_processing\t" + "\t".join('"GC-RMA"' for _ in sample_ids) + "\n")
        stream.write("!Sample_characteristics_ch1\t" + "\t".join(f'"tissue: {item}"' for item in tissue_labels) + "\n")
        stream.write("!Sample_characteristics_ch1\t" + "\t".join(
            f'"hiv status: {"HIV positive" if index % 2 else "HIV negative"}"'
            for index in range(1, 9)
        ) + "\n")
        stream.write("!Sample_characteristics_ch1\t" + "\t".join(
            f'"site: {"Malawi" if index % 2 else "South Africa"}"'
            for index in range(1, 9)
        ) + "\n")
        stream.write('!series_matrix_table_begin\n')
        stream.write('"ID_REF"\t' + "\t".join(f'"{item}"' for item in sample_ids) + "\n")
        stream.write('"probe_a"\t' + "\t".join(str(i) for i in range(1, 9)) + "\n")
        stream.write('"probe_b"\t' + "\t".join(str(i + 10) for i in range(1, 9)) + "\n")
        stream.write('!series_matrix_table_end\n')


def test_geo_matrix_conversion_preserves_ids_and_joins_labels(tmp_path):
    source = tmp_path / "series_matrix.txt.gz"
    _write_matrix(source)
    prepared = load_geo_series_matrix(
        source,
        expected_platform="GPL570",
        label_characteristic="tissue",
        label_map={"normal breast": "normal", "breast cancer": "cancer"},
    )

    assert prepared.expression.shape == (8, 2)
    assert prepared.expression.index.tolist() == [f"GSM{i}" for i in range(1, 9)]
    assert prepared.expression.columns.tolist() == ["probe_a", "probe_b"]
    assert prepared.expression.loc["GSM2", "probe_a"] == 2.0
    assert prepared.labels["GSM1"] == "normal"
    assert prepared.labels["GSM8"] == "cancer"
    assert prepared.sample_metadata.empty
    assert prepared.metadata["source_processing"] == ["GC-RMA"]

    outputs = write_prepared_geo_series(
        prepared,
        tmp_path / "prepared",
        dataset_id="example",
        organism="Homo sapiens",
        source_path=source,
        processing_notes=["Verified source processing note."],
    )
    config = json.loads(outputs["config"].read_text(encoding="utf-8"))
    assert config["preprocessing"]["performed_by_source"] == [
        "GC-RMA",
        "Verified source processing note.",
    ]
    expression, labels, report = load_expression_dataset(
        outputs["expression"],
        sample_id_column="sample_id",
        labels_path=outputs["labels"],
        labels_id_column="sample_id",
        label_column="label",
        outer_splits=2,
        inner_splits=2,
    )
    assert expression.index.tolist() == labels.index.tolist()
    assert report.sample_id_mode == "joined_by_id"


def test_geo_matrix_rejects_platform_mismatch_and_unmapped_classes(tmp_path):
    source = tmp_path / "series_matrix.txt.gz"
    _write_matrix(source, platform="GPL570", second_label="other disease")

    with pytest.raises(GeoSeriesMatrixError, match="expected GPL80"):
        load_geo_series_matrix(
            source,
            expected_platform="GPL80",
            label_characteristic="tissue",
            label_map={"normal breast": "normal", "breast cancer": "cancer"},
            unmapped_labels="exclude",
        )

    with pytest.raises(GeoSeriesMatrixError, match="Unmapped 'tissue' values"):
        load_geo_series_matrix(
            source,
            expected_platform="GPL570",
            label_characteristic="tissue",
            label_map={"normal breast": "normal", "breast cancer": "cancer"},
        )


def test_geo_matrix_can_explicitly_exclude_unmapped_label_group(tmp_path):
    source = tmp_path / "series_matrix.txt.gz"
    _write_matrix(source, second_label="other disease")
    prepared = load_geo_series_matrix(
        source,
        expected_platform="GPL570",
        label_characteristic="tissue",
        label_map={"normal breast": "normal", "breast cancer": "cancer"},
        unmapped_labels="exclude",
    )

    assert prepared.expression.index.tolist() == ["GSM1", "GSM2", "GSM3", "GSM4", "GSM6", "GSM7", "GSM8"]
    assert prepared.metadata["excluded_samples"] == 1


def test_geo_matrix_can_preserve_selected_sample_characteristics(tmp_path):
    source = tmp_path / "series_matrix.txt.gz"
    _write_matrix(source)
    prepared = load_geo_series_matrix(
        source,
        expected_platform="GPL570",
        label_characteristic="tissue",
        label_map={"normal breast": "normal", "breast cancer": "cancer"},
        metadata_characteristics=["hiv status", "site"],
    )

    assert prepared.sample_metadata.columns.tolist() == ["hiv status", "site"]
    assert prepared.sample_metadata.loc["GSM1", "hiv status"] == "HIV positive"
    assert prepared.sample_metadata.loc["GSM1", "site"] == "Malawi"
