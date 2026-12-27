"""Load a validated dataset and its platform-aligned pathway incidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import sparse

from .dataset_input import DatasetInputReport, load_expression_dataset
from .kegg import build_kegg_incidence
from .platform_annotations import (
    PlatformAnnotation,
    load_registered_annotation,
    summarize_annotation_coverage,
)


@dataclass
class ConfiguredDataset:
    config: dict[str, Any]
    expression: pd.DataFrame
    labels: pd.Series
    input_report: DatasetInputReport
    annotation: PlatformAnnotation
    annotation_sha256: str | None
    coverage: dict[str, Any]
    incidence: sparse.csr_matrix
    pathway_hashes: dict[str, str]


def load_configured_dataset(
    config_path: str | Path, *, outer_splits: int = 5, inner_splits: int = 2
) -> ConfiguredDataset:
    """Resolve paths relative to the contract and preserve expression column order."""
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("orientation", "samples_by_features") != "samples_by_features":
        raise ValueError("Only samples_by_features orientation is supported.")
    expression, labels, report = load_expression_dataset(
        path.parent / config["expression_file"],
        sample_id_column=config.get("sample_id_column", "sample_id"),
        labels_path=path.parent / config["labels_file"],
        labels_id_column=config.get("labels_id_column", "sample_id"),
        label_column=config.get("label_column", "label"),
        dataset_id=config.get("dataset_id"),
        modality=config.get("modality", "microarray"),
        organism=config.get("organism"),
        platform=config.get("platform_id"),
        expression_scale=config.get("expression_type"),
        preprocessing_description="; ".join(
            config.get("preprocessing", {}).get("performed_by_source", [])
        ),
        outer_splits=outer_splits,
        inner_splits=inner_splits,
    )
    annotation, spec, digest = load_registered_annotation(config["platform_id"])
    if config.get("organism") and config["organism"].casefold() != spec.organism.casefold():
        raise ValueError("Dataset organism does not match the registered platform annotation.")
    # The current cached KEGG snapshot is human-specific.
    if spec.organism.casefold() != "homo sapiens":
        raise ValueError("A compatible organism-specific KEGG snapshot is required.")
    feature_ids = expression.columns.tolist()
    coverage = summarize_annotation_coverage(feature_ids, annotation)
    incidence, hashes = build_kegg_incidence(
        feature_ids,
        annotation_path=spec.path,
        probe_column=spec.probe_column,
        gene_symbol_column=spec.gene_symbol_column,
    )
    coverage["pathway_mapped_features"] = int((incidence.getnnz(axis=1) > 0).sum())
    return ConfiguredDataset(
        config, expression, labels, report, spec, digest, coverage, incidence, hashes
    )
