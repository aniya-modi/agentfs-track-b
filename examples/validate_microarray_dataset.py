"""Validate a canonical microarray dataset and its registered annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentfs.dataset_input import load_expression_dataset
from agentfs.kegg import build_kegg_incidence
from agentfs.platform_annotations import (
    load_registered_annotation,
    summarize_annotation_coverage,
)


def _write_report(report: dict[str, Any], json_path: Path) -> tuple[Path, Path]:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = json_path.with_suffix(".md")
    lines = [
        f"# Validation report: {report.get('dataset_id', 'unknown dataset')}",
        "",
        f"**Status:** {report['status']}",
    ]
    if report.get("error"):
        lines.extend(["", f"**Blocking error:** {report['error']}"])
    input_report = report.get("input")
    if input_report:
        lines.extend(
            [
                "",
                "## Input",
                "",
                f"- Platform: {input_report.get('platform')}",
                f"- Shape: {input_report.get('n_samples')} samples × {input_report.get('n_features')} features",
                f"- Classes: `{input_report.get('class_counts')}`",
                f"- Label alignment: {input_report.get('sample_id_mode')}",
                f"- Observed expression range: {input_report.get('minimum_expression_value')} to {input_report.get('maximum_expression_value')}",
                f"- Missing/non-finite values: {input_report.get('missing_value_count')} / {input_report.get('nonfinite_value_count')}",
                f"- Constant/near-zero-variance features: {input_report.get('constant_feature_count')} / {input_report.get('near_zero_variance_feature_count')}",
            ]
        )
        if input_report.get("warnings"):
            lines.extend(["", "Warnings:", *[f"- {warning}" for warning in input_report["warnings"]]])
    annotation = report.get("annotation")
    if annotation:
        lines.extend(
            [
                "",
                "## Platform annotation",
                "",
                f"- Source: {annotation.get('source')}",
                f"- Release: {annotation.get('source_release')}",
                f"- SHA-256: `{annotation.get('sha256')}`",
                f"- Coverage: {annotation.get('coverage', {}).get('mapped_features')} / {annotation.get('coverage', {}).get('total_features')} features",
                f"- Unmapped / ambiguous: {annotation.get('coverage', {}).get('unmapped_features')} / {annotation.get('coverage', {}).get('ambiguous_features')}",
            ]
        )
    pathway = report.get("pathway_incidence")
    if pathway:
        lines.extend(
            [
                "",
                "## Pathway mapping",
                "",
                f"- Features × pathways: {pathway.get('shape')}",
                f"- Probe-pathway memberships: {pathway.get('memberships')}",
            ]
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Dataset JSON from the input contract.")
    parser.add_argument("--report", type=Path, default=None, help="JSON report output path.")
    parser.add_argument("--outer-splits", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=2)
    parser.add_argument("--with-kegg", action="store_true", help="Also build/check KEGG pathway incidence.")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.parent
    expression_path = base_dir / config["expression_file"]
    labels_path = base_dir / config["labels_file"]
    report_path = args.report or base_dir / "validation_report.json"
    report: dict[str, Any] = {"dataset_id": config.get("dataset_id"), "status": "blocked"}

    try:
        expression, _labels, input_report = load_expression_dataset(
            expression_path,
            label_column=config.get("label_column", "label"),
            sample_id_column=config.get("sample_id_column", "sample_id"),
            labels_path=labels_path,
            labels_id_column=config.get("labels_id_column", "sample_id"),
            dataset_id=config.get("dataset_id"),
            modality=config.get("modality", "microarray"),
            organism=config.get("organism"),
            platform=config.get("platform_id"),
            expression_scale=config.get("expression_type"),
            preprocessing_description="; ".join(
                config.get("preprocessing", {}).get("performed_by_source", [])
            ),
            expected_expression_minimum=config.get("expected_expression_minimum"),
            expected_expression_maximum=config.get("expected_expression_maximum"),
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
        )
        report["input"] = input_report.to_dict()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        report["error"] = str(exc)
        outputs = _write_report(report, report_path)
        parser.exit(2, f"Validation blocked: {exc}\nReports: {outputs[0]} and {outputs[1]}\n")

    platform_id = config.get("platform_id")
    if platform_id:
        try:
            annotation, spec, digest = load_registered_annotation(platform_id)
            feature_ids = [str(feature_id) for feature_id in expression.columns]
            coverage = summarize_annotation_coverage(feature_ids, annotation)
            report["annotation"] = {
                "platform_id": spec.platform_id,
                "title": spec.title,
                "organism": spec.organism,
                "source": spec.source,
                "source_release": spec.source_release,
                "source_url": spec.source_url,
                "sha256": digest,
                "coverage": {key: value for key, value in coverage.items() if key != "unmapped_feature_ids"},
                "unmapped_feature_ids_sample": coverage["unmapped_feature_ids"][:25],
            }
            if args.with_kegg and coverage["mapped_features"]:
                incidence, hashes = build_kegg_incidence(
                    feature_ids,
                    annotation_path=spec.path,
                    probe_column=spec.probe_column,
                    gene_symbol_column=spec.gene_symbol_column,
                )
                report["pathway_incidence"] = {
                    "shape": list(incidence.shape),
                    "memberships": int(incidence.nnz),
                    "snapshot_hashes": hashes,
                }
        except (FileNotFoundError, OSError, ValueError) as exc:
            report["annotation_error"] = str(exc)
    report["status"] = "valid" if not report.get("annotation_error") else "valid_input_annotation_unavailable"
    outputs = _write_report(report, report_path)
    print(f"Validation status: {report['status']}")
    print(f"Input: {input_report.n_samples} samples × {input_report.n_features} features; classes={input_report.class_counts}")
    if "annotation" in report:
        coverage = report["annotation"]["coverage"]
        print(
            f"Annotation: {coverage['mapped_features']}/{coverage['total_features']} mapped "
            f"({coverage['coverage_fraction']:.1%}); {coverage['unmapped_features']} unmapped; "
            f"{coverage['ambiguous_features']} ambiguous."
        )
    if report.get("pathway_incidence"):
        pathway = report["pathway_incidence"]
        print(f"Pathway incidence: {pathway['shape']}; {pathway['memberships']} memberships.")
    if report.get("annotation_error"):
        print(f"Annotation unavailable: {report['annotation_error']}")
    print(f"Reports: {outputs[0]} and {outputs[1]}")


if __name__ == "__main__":
    main()
