"""Read labeled NCBI GEO Series Matrix files into the project input contract."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class GeoSeriesMatrixError(ValueError):
    """Raised when a GEO Series Matrix cannot meet the local input contract."""


@dataclass
class PreparedGeoSeries:
    expression: pd.DataFrame
    labels: pd.Series
    sample_metadata: pd.DataFrame
    metadata: dict[str, object]


def _fields(line: str) -> list[str]:
    return next(csv.reader([line], delimiter="\t"))


def _normalized_label(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def load_geo_series_matrix(
    path: str | Path,
    *,
    expected_platform: str,
    label_characteristic: str,
    label_map: Mapping[str, str],
    unmapped_labels: str = "error",
    metadata_characteristics: Sequence[str] = (),
) -> PreparedGeoSeries:
    """Load a GEO matrix and map one named sample characteristic to labels.

    GEO stores matrix rows as features and columns as samples. This function
    validates the platform and sample identifiers, extracts one explicitly
    chosen sample characteristic, and returns samples-by-features data.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"GEO Series Matrix does not exist: {source}")
    if unmapped_labels not in {"error", "exclude"}:
        raise ValueError("unmapped_labels must be 'error' or 'exclude'.")

    normalized_map = {_normalized_label(key): value for key, value in label_map.items()}
    if not normalized_map or any(not value.strip() for value in normalized_map.values()):
        raise ValueError("label_map must contain non-empty source and target labels.")

    platform_id: str | None = None
    geo_sample_ids: list[str] | None = None
    sample_label_values: dict[str, str] = {}
    extra_characteristics = {
        _normalized_label(key): key for key in metadata_characteristics
    }
    sample_metadata_values: dict[str, dict[str, str]] = {}
    processing_records: list[str] = []
    table_header: list[str] | None = None
    feature_ids: list[str] = []
    seen_feature_ids: set[str] = set()
    feature_rows: list[np.ndarray] = []
    value_min = float("inf")
    value_max = float("-inf")
    non_finite_count = 0
    saw_table_end = False
    label_key = _normalized_label(label_characteristic)

    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        for line in stream:
            if line.startswith("!Series_platform_id"):
                fields = _fields(line)
                platform_id = fields[1].strip() if len(fields) > 1 else None
            elif line.startswith("!Sample_geo_accession"):
                fields = _fields(line)
                geo_sample_ids = [item.strip() for item in fields[1:]]
            elif line.startswith("!Sample_data_processing"):
                fields = _fields(line)
                processing_records.extend(item.strip() for item in fields[1:] if item.strip())
            elif line.startswith("!Sample_characteristics_ch1"):
                fields = _fields(line)
                values = [item.strip() for item in fields[1:]]
                if geo_sample_ids is None or len(values) != len(geo_sample_ids):
                    raise GeoSeriesMatrixError(
                        "GEO sample characteristics do not align with !Sample_geo_accession."
                    )
                for sample_id, raw_value in zip(geo_sample_ids, values, strict=True):
                    if ":" not in raw_value:
                        continue
                    key, value = raw_value.split(":", maxsplit=1)
                    normalized_value = _normalized_label(value)
                    normalized_key = _normalized_label(key)
                    if normalized_key == label_key:
                        previous = sample_label_values.get(sample_id)
                        if previous is not None and previous != normalized_value:
                            raise GeoSeriesMatrixError(
                                f"Conflicting {label_characteristic!r} values for sample {sample_id}."
                            )
                        sample_label_values[sample_id] = normalized_value
                    elif normalized_key in extra_characteristics:
                        metadata_name = extra_characteristics[normalized_key]
                        values_by_sample = sample_metadata_values.setdefault(sample_id, {})
                        previous = values_by_sample.get(metadata_name)
                        if previous is not None and previous != value.strip():
                            raise GeoSeriesMatrixError(
                                f"Conflicting {metadata_name!r} values for sample {sample_id}."
                            )
                        values_by_sample[metadata_name] = value.strip()
            elif line.startswith("!series_matrix_table_begin"):
                header_line = stream.readline()
                if not header_line:
                    raise GeoSeriesMatrixError("GEO matrix table has no header row.")
                table_header = [item.strip() for item in _fields(header_line)]
                break

        if platform_id is None:
            raise GeoSeriesMatrixError("GEO matrix is missing !Series_platform_id.")
        if platform_id.casefold() != expected_platform.strip().casefold():
            raise GeoSeriesMatrixError(
                f"GEO matrix platform is {platform_id}, expected {expected_platform}."
            )
        if not geo_sample_ids:
            raise GeoSeriesMatrixError("GEO matrix is missing !Sample_geo_accession.")
        if len(geo_sample_ids) != len(set(geo_sample_ids)):
            raise GeoSeriesMatrixError("GEO matrix has duplicate sample IDs.")
        if table_header is None or len(table_header) < 3:
            raise GeoSeriesMatrixError("GEO matrix header must contain feature and sample IDs.")

        table_sample_ids = table_header[1:]
        if len(table_sample_ids) != len(set(table_sample_ids)):
            raise GeoSeriesMatrixError("GEO matrix table has duplicate sample IDs.")
        if set(table_sample_ids) != set(geo_sample_ids):
            missing = sorted(set(geo_sample_ids) - set(table_sample_ids))
            extra = sorted(set(table_sample_ids) - set(geo_sample_ids))
            raise GeoSeriesMatrixError(
                f"GEO table/sample metadata IDs differ; missing={missing[:5]}, extra={extra[:5]}."
            )

        missing_labels = [sample_id for sample_id in geo_sample_ids if sample_id not in sample_label_values]
        if missing_labels and unmapped_labels == "error":
            raise GeoSeriesMatrixError(
                f"Samples lack characteristic {label_characteristic!r}: {missing_labels[:5]}"
            )
        unknown_labels = sorted(
            {sample_label_values[sample_id] for sample_id in geo_sample_ids if sample_id in sample_label_values}
            - set(normalized_map)
        )
        if unknown_labels and unmapped_labels == "error":
            raise GeoSeriesMatrixError(
                f"Unmapped {label_characteristic!r} values: {unknown_labels}. "
                "Supply an explicit label map or choose unmapped_labels='exclude'."
            )
        included_sample_ids = [
            sample_id
            for sample_id in table_sample_ids
            if sample_id in sample_label_values
            and sample_label_values[sample_id] in normalized_map
        ]
        if not included_sample_ids:
            raise GeoSeriesMatrixError("No samples remain after applying the label map.")
        table_indices = [table_sample_ids.index(sample_id) + 1 for sample_id in included_sample_ids]
        missing_characteristics = [
            (sample_id, characteristic)
            for sample_id in included_sample_ids
            for characteristic in metadata_characteristics
            if characteristic not in sample_metadata_values.get(sample_id, {})
        ]
        if missing_characteristics:
            raise GeoSeriesMatrixError(
                "Samples lack requested metadata characteristics: "
                f"{missing_characteristics[:5]}"
            )

        reader = csv.reader(stream, delimiter="\t")
        for row_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if row[0].startswith("!series_matrix_table_end"):
                saw_table_end = True
                break
            if len(row) != len(table_header):
                raise GeoSeriesMatrixError(
                    f"Matrix row {row_number} has {len(row)} columns; expected {len(table_header)}."
                )
            feature_id = row[0].strip()
            if not feature_id:
                raise GeoSeriesMatrixError(f"Matrix row {row_number} has an empty feature ID.")
            if feature_id in seen_feature_ids:
                raise GeoSeriesMatrixError(f"Duplicate feature ID in GEO matrix: {feature_id}")
            try:
                values = np.asarray([float(row[index]) for index in table_indices], dtype=np.float64)
            except ValueError as exc:
                raise GeoSeriesMatrixError(
                    f"Matrix row for feature {feature_id!r} contains non-numeric values."
                ) from exc
            non_finite_count += int((~np.isfinite(values)).sum())
            if not np.isfinite(values).all():
                raise GeoSeriesMatrixError(f"Matrix row for feature {feature_id!r} contains non-finite values.")
            value_min = min(value_min, float(values.min()))
            value_max = max(value_max, float(values.max()))
            feature_ids.append(feature_id)
            seen_feature_ids.add(feature_id)
            feature_rows.append(values)

    if not saw_table_end:
        raise GeoSeriesMatrixError("GEO matrix is missing !series_matrix_table_end.")
    if not feature_ids:
        raise GeoSeriesMatrixError("GEO matrix contains no feature rows.")

    sample_by_feature = np.stack(feature_rows, axis=1)
    expression = pd.DataFrame(sample_by_feature, index=included_sample_ids, columns=feature_ids)
    expression.index.name = "sample_id"
    labels = pd.Series(
        [normalized_map[sample_label_values[sample_id]] for sample_id in included_sample_ids],
        index=included_sample_ids,
        name="label",
    )
    sample_metadata = pd.DataFrame(
        [sample_metadata_values.get(sample_id, {}) for sample_id in included_sample_ids],
        index=included_sample_ids,
        columns=list(metadata_characteristics),
    )
    sample_metadata.index.name = "sample_id"
    label_counts = {str(key): int(value) for key, value in Counter(labels.tolist()).items()}
    metadata: dict[str, object] = {
        "platform_id": platform_id,
        "label_characteristic": label_characteristic,
        "label_map": dict(label_map),
        "excluded_samples": len(geo_sample_ids) - len(included_sample_ids),
        "excluded_missing_label_samples": len(missing_labels),
        "excluded_unmapped_label_samples": sum(
            sample_id in sample_label_values
            and sample_label_values[sample_id] not in normalized_map
            for sample_id in geo_sample_ids
        ),
        "source_processing": list(dict.fromkeys(processing_records)),
        "sample_count": int(expression.shape[0]),
        "feature_count": int(expression.shape[1]),
        "class_counts": label_counts,
        "value_min": value_min,
        "value_max": value_max,
        "non_finite_count": non_finite_count,
        "orientation": "samples_by_features",
        "sample_metadata_columns": list(metadata_characteristics),
    }
    return PreparedGeoSeries(
        expression=expression,
        labels=labels,
        sample_metadata=sample_metadata,
        metadata=metadata,
    )


def write_prepared_geo_series(
    prepared: PreparedGeoSeries,
    output_dir: str | Path,
    *,
    dataset_id: str,
    organism: str,
    source_path: str | Path,
    source_url: str | None = None,
    processing_notes: Sequence[str] = (),
) -> dict[str, Path]:
    """Write canonical sample-by-feature data, ID-joined labels, and config."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    expression_path = output / "expression.tsv.gz"
    labels_path = output / "labels.csv"
    config_path = output / "dataset.json"
    metadata_path = output / "sample_metadata.csv"
    prepared.expression.to_csv(
        expression_path,
        sep="\t",
        index=True,
        index_label="sample_id",
        compression="gzip",
        float_format="%.10g",
    )
    prepared.labels.rename_axis("sample_id").reset_index().to_csv(labels_path, index=False)
    if len(prepared.sample_metadata.columns):
        prepared.sample_metadata.reset_index().to_csv(metadata_path, index=False)
    source = Path(source_path)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    config = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "modality": "microarray",
        "organism": organism,
        "platform_id": prepared.metadata["platform_id"],
        "expression_type": "processed_microarray_expression",
        "orientation": "samples_by_features",
        "expression_file": expression_path.name,
        "labels_file": labels_path.name,
        "sample_metadata_file": metadata_path.name if len(prepared.sample_metadata.columns) else None,
        "sample_id_column": "sample_id",
        "labels_id_column": "sample_id",
        "label_column": "label",
        "preprocessing": {
            "performed_by_source": list(
                dict.fromkeys(
                    [
                        *prepared.metadata["source_processing"],
                        *(note.strip() for note in processing_notes if note.strip()),
                    ]
                )
            ),
            "additional_transformations_applied": [],
        },
        "source": {
            "geo_source_url": source_url,
            "geo_series_matrix": str(source),
            "geo_series_matrix_sha256": source_hash,
            "label_characteristic": prepared.metadata["label_characteristic"],
            "label_map": prepared.metadata["label_map"],
        },
        "validation_summary": prepared.metadata,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return {"expression": expression_path, "labels": labels_path, "config": config_path}
