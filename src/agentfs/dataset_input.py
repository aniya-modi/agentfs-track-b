"""Input loading and validation for tabular expression datasets."""

from __future__ import annotations

import csv
import gzip
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetInputReport:
    """Aggregate input-validation results safe to print or serialize."""

    dataset_id: str
    modality: str
    organism: str | None
    platform: str | None
    expression_scale: str | None
    preprocessing_description: str | None
    orientation: str
    input_format: str
    n_samples: int
    n_features: int
    class_counts: dict[str, int]
    class_imbalance_ratio: float
    sample_id_mode: str
    missing_value_count: int
    nonfinite_value_count: int
    minimum_expression_value: float
    maximum_expression_value: float
    expected_expression_minimum: float | None
    expected_expression_maximum: float | None
    constant_feature_count: int
    near_zero_variance_feature_count: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _delimiter(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if ".tsv" in suffixes or ".tab" in suffixes:
        return "\t"
    if ".csv" in suffixes:
        return ","
    raise ValueError(
        f"Unsupported table format for {path.name!r}; use a .csv, .tsv, .csv.gz, or .tsv.gz file."
    )


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    delimiter = _delimiter(path)

    # pandas renames duplicate headers while parsing. Read the raw header first
    # so duplicate feature IDs are reported instead of silently changed.
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        try:
            header = next(csv.reader(handle, delimiter=delimiter))
        except StopIteration as exc:
            raise ValueError(f"Input file is empty: {path}") from exc
    normalized_header = [str(value).strip() for value in header]
    if not normalized_header or any(not value for value in normalized_header):
        raise ValueError(f"Input file {path.name!r} contains an empty column name.")
    duplicates = sorted(name for name, count in Counter(normalized_header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Input file has duplicate column names: {duplicates[:10]}")

    frame = pd.read_csv(path, sep=delimiter, compression="infer")
    frame.columns = normalized_header
    if frame.empty:
        raise ValueError(f"Input table has a header but no data rows: {path}")
    return frame


def load_expression_dataset(
    expression_path: str | Path,
    *,
    label_column: str = "target",
    sample_id_column: str | None = None,
    labels_path: str | Path | None = None,
    labels_id_column: str | None = None,
    dataset_id: str | None = None,
    modality: str = "microarray",
    organism: str | None = None,
    platform: str | None = None,
    expression_scale: str | None = None,
    preprocessing_description: str | None = None,
    expected_expression_minimum: float | None = None,
    expected_expression_maximum: float | None = None,
    near_zero_variance_threshold: float = 1e-8,
    outer_splits: int = 3,
    inner_splits: int = 2,
) -> tuple[pd.DataFrame, pd.Series, DatasetInputReport]:
    """Load a samples-by-features table and align labels using stable IDs.

    When labels are embedded in the expression table, ``sample_id_column`` is
    used if supplied. The legacy Golub reference has no sample-ID column, so
    omitting it explicitly selects row-order alignment and the report records
    that limitation. A separate labels table always requires sample IDs in
    both files and is joined by ID, never by row position.

    Only labeled tabular microarray input is supported by this first version.
    Missing and non-finite expression values are rejected. Learned transforms
    and imputation are intentionally left to fold-local pipeline steps.
    """
    expression_file = Path(expression_path)
    if modality != "microarray":
        raise ValueError(
            f"Unsupported modality {modality!r}; this workflow currently supports microarray data only."
        )
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("outer_splits and inner_splits must both be at least 2.")
    if not np.isfinite(near_zero_variance_threshold) or near_zero_variance_threshold < 0:
        raise ValueError("near_zero_variance_threshold must be finite and non-negative.")
    for bound_name, bound in (
        ("expected_expression_minimum", expected_expression_minimum),
        ("expected_expression_maximum", expected_expression_maximum),
    ):
        if bound is not None and not np.isfinite(bound):
            raise ValueError(f"{bound_name} must be finite when supplied.")
    if (
        expected_expression_minimum is not None
        and expected_expression_maximum is not None
        and expected_expression_minimum > expected_expression_maximum
    ):
        raise ValueError("expected_expression_minimum cannot exceed expected_expression_maximum.")

    frame = _read_table(expression_file)
    if labels_path is None:
        if label_column not in frame.columns:
            raise ValueError(f"Target column {label_column!r} was not found in {expression_file}.")
        raw_labels = frame[label_column]
        frame = frame.drop(columns=[label_column])
        if sample_id_column is None:
            sample_ids = pd.Index(
                [f"row_{index + 1}" for index in range(len(frame))],
                name="sample_id",
            )
            sample_id_mode = "row_order_implicit"
            warnings = (
                (
                    "No sample ID column was supplied; alignment within this file uses row order. "
                    "Separate labels files cannot use this fallback."
                ),
            )
        else:
            if sample_id_column not in frame.columns:
                raise ValueError(
                    f"Sample ID column {sample_id_column!r} was not found in {expression_file}."
                )
            sample_ids = _validated_ids(frame[sample_id_column], "sample")
            frame = frame.drop(columns=[sample_id_column])
            sample_id_mode = "explicit_column"
            warnings = ()
        labels = pd.Series(raw_labels.to_numpy(), index=sample_ids, name=label_column)
    else:
        if sample_id_column is None:
            raise ValueError(
                "A separate labels file requires --sample-id-column in the expression table."
            )
        if sample_id_column not in frame.columns:
            raise ValueError(
                f"Sample ID column {sample_id_column!r} was not found in {expression_file}."
            )
        sample_ids = _validated_ids(frame[sample_id_column], "expression sample")
        frame = frame.drop(columns=[sample_id_column])
        if label_column in frame.columns:
            raise ValueError(
                f"Target column {label_column!r} must be kept in the separate labels file, "
                "not duplicated in the expression matrix."
            )

        labels_frame = _read_table(Path(labels_path))
        label_id = labels_id_column or sample_id_column
        for required in (label_id, label_column):
            if required not in labels_frame.columns:
                raise ValueError(f"Column {required!r} was not found in labels file {labels_path}.")
        label_ids = _validated_ids(labels_frame[label_id], "label sample")
        if labels_frame[label_column].isna().any():
            raise ValueError(f"Target column {label_column!r} contains missing labels.")
        if label_ids.has_duplicates:
            raise ValueError("Labels file contains duplicate sample IDs.")
        expression_only = sample_ids.difference(label_ids)
        labels_only = label_ids.difference(sample_ids)
        if len(expression_only) or len(labels_only):
            raise ValueError(
                "Expression and labels sample IDs must match exactly; "
                f"missing labels for {len(expression_only)} samples and "
                f"{len(labels_only)} extra labels."
            )
        labels = pd.Series(
            labels_frame.set_index(label_id).loc[sample_ids, label_column].to_numpy(),
            index=sample_ids,
            name=label_column,
        )
        sample_id_mode = "joined_by_id"
        warnings = ()

    feature_ids = [str(value).strip() for value in frame.columns]
    if not feature_ids or any(not feature_id for feature_id in feature_ids):
        raise ValueError("Expression matrix must have non-empty feature IDs.")
    if len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Feature IDs must be unique after trimming whitespace.")
    if any(re.fullmatch(r"GENE_\d+", feature_id, flags=re.IGNORECASE) for feature_id in feature_ids):
        raise ValueError("Generated GENE_n placeholders are not accepted as feature IDs.")
    frame.columns = feature_ids
    if frame.shape[1] == 0:
        raise ValueError("Expression matrix has no feature columns after removing metadata columns.")

    nonnumeric = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column].dtype)
    ]
    if nonnumeric:
        raise ValueError(
            "Expression features must be numeric. Non-numeric columns: "
            f"{nonnumeric[:10]}"
        )
    values = frame.to_numpy(dtype=float, copy=False, na_value=np.nan)
    missing_count = int(pd.isna(values).sum())
    if missing_count:
        raise ValueError(
            f"Expression matrix contains {missing_count} missing values; clean the input "
            "or add fold-local imputation before analysis."
        )
    nonfinite_count = int((~np.isfinite(values)).sum())
    if nonfinite_count:
        raise ValueError(
            f"Expression matrix contains {nonfinite_count} infinite or non-finite values."
        )
    minimum_expression_value = float(values.min())
    maximum_expression_value = float(values.max())
    if (
        expected_expression_minimum is not None
        and minimum_expression_value < expected_expression_minimum
    ):
        raise ValueError(
            f"Expression minimum {minimum_expression_value:g} is below the declared lower bound "
            f"{expected_expression_minimum:g}."
        )
    if (
        expected_expression_maximum is not None
        and maximum_expression_value > expected_expression_maximum
    ):
        raise ValueError(
            f"Expression maximum {maximum_expression_value:g} is above the declared upper bound "
            f"{expected_expression_maximum:g}."
        )
    if labels.isna().any():
        raise ValueError(f"Target column {label_column!r} contains missing labels.")
    if labels.nunique(dropna=True) < 2:
        raise ValueError("At least two distinct target classes are required.")

    class_counts = labels.value_counts(dropna=False, sort=False)
    min_class_count = int(class_counts.min())
    outer_training_min = min_class_count - int(np.ceil(min_class_count / outer_splits))
    if min_class_count < outer_splits or outer_training_min < inner_splits:
        counts_text = {str(label): int(count) for label, count in class_counts.items()}
        raise ValueError(
            "Requested stratified nested CV is not feasible for the class counts "
            f"{counts_text} with outer_splits={outer_splits} and "
            f"inner_splits={inner_splits}. Reduce the fold counts or add samples."
        )

    expression = frame.reset_index(drop=True)
    expression.index = sample_ids
    labels.index = sample_ids
    constant_features = int((frame.nunique(dropna=False) <= 1).sum())
    feature_variances = frame.var(axis=0, skipna=False)
    near_zero_variance_features = int(
        (feature_variances <= near_zero_variance_threshold).sum()
    )
    warnings_list = list(warnings)
    if expression_scale is None:
        warnings_list.append(
            "Expression scale was not declared; no transformation was inferred or applied."
        )
    if preprocessing_description is None:
        warnings_list.append(
            "Preprocessing history was not declared; values were validated but not transformed."
        )
    if expected_expression_minimum is None and expected_expression_maximum is None:
        warnings_list.append(
            "No dataset-specific expression-value bounds were declared; review the observed range."
        )
    smallest_class = int(class_counts.min())
    largest_class = int(class_counts.max())
    report = DatasetInputReport(
        dataset_id=dataset_id or expression_file.name,
        modality=modality,
        organism=organism,
        platform=platform,
        expression_scale=expression_scale,
        preprocessing_description=preprocessing_description,
        orientation="samples_by_features",
        input_format="TSV" if _delimiter(expression_file) == "\t" else "CSV",
        n_samples=int(frame.shape[0]),
        n_features=int(frame.shape[1]),
        class_counts={str(label): int(count) for label, count in class_counts.items()},
        class_imbalance_ratio=float(largest_class / smallest_class),
        sample_id_mode=sample_id_mode,
        missing_value_count=missing_count,
        nonfinite_value_count=nonfinite_count,
        minimum_expression_value=minimum_expression_value,
        maximum_expression_value=maximum_expression_value,
        expected_expression_minimum=expected_expression_minimum,
        expected_expression_maximum=expected_expression_maximum,
        constant_feature_count=constant_features,
        near_zero_variance_feature_count=near_zero_variance_features,
        warnings=tuple(warnings_list),
    )
    return expression, labels, report


def _validated_ids(values: pd.Series, role: str) -> pd.Index:
    if values.isna().any():
        raise ValueError(f"{role.capitalize()} IDs must not be missing.")
    ids = pd.Index(values.astype(str).str.strip(), name="sample_id")
    if any(not value for value in ids):
        raise ValueError(f"{role.capitalize()} IDs must not be empty.")
    if ids.has_duplicates:
        raise ValueError(f"{role.capitalize()} IDs must be unique.")
    return ids
