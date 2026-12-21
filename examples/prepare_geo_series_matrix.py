"""Convert a GEO Series Matrix to the project input contract.

Example:
    python examples/prepare_geo_series_matrix.py \
        --input data/raw/GSE42568_series_matrix.txt.gz \
        --output-dir data/processed/GSE42568 \
        --platform GPL570 \
        --label-characteristic tissue \
        --label-map "normal breast=normal" \
        --label-map "breast cancer=breast_cancer"
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from agentfs.geo_series import load_geo_series_matrix, write_prepared_geo_series


def _parse_label_map(items: list[str]) -> dict[str, str]:
    label_map: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Label map must use source=target syntax: {item!r}")
        source, target = item.split("=", maxsplit=1)
        source, target = source.strip(), target.strip()
        if not source or not target:
            raise ValueError(f"Label map source and target must be non-empty: {item!r}")
        if source.casefold() in {key.casefold() for key in label_map}:
            raise ValueError(f"Duplicate source label in mapping: {source!r}")
        label_map[source] = target
    return label_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--organism", default="Homo sapiens")
    parser.add_argument("--source-url", default=None, help="GEO URL used to obtain the matrix.")
    parser.add_argument(
        "--source-processing",
        action="append",
        default=[],
        help="Verified preprocessing note from the GEO record (repeatable).",
    )
    parser.add_argument("--label-characteristic", required=True)
    parser.add_argument("--label-map", action="append", default=[], metavar="SOURCE=TARGET")
    parser.add_argument(
        "--sample-characteristic",
        action="append",
        default=[],
        help="Additional sample characteristic to preserve (repeatable).",
    )
    parser.add_argument(
        "--unmapped-labels",
        choices=["error", "exclude"],
        default="error",
        help="Whether sample classes absent from --label-map should stop conversion or be excluded.",
    )
    args = parser.parse_args()
    try:
        label_map = _parse_label_map(args.label_map)
        prepared = load_geo_series_matrix(
            args.input,
            expected_platform=args.platform,
            label_characteristic=args.label_characteristic,
            label_map=label_map,
            unmapped_labels=args.unmapped_labels,
            metadata_characteristics=args.sample_characteristic,
        )
        dataset_id = args.input.name.split("_series_matrix", maxsplit=1)[0]
        outputs = write_prepared_geo_series(
            prepared,
            args.output_dir,
            dataset_id=dataset_id,
            organism=args.organism,
            source_path=args.input,
            source_url=args.source_url,
            processing_notes=args.source_processing,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        parser.exit(2, f"GEO input preparation failed: {exc}\n")

    print(f"Dataset: {dataset_id}; platform: {prepared.metadata['platform_id']}")
    print(
        f"Prepared {prepared.expression.shape[0]} samples × "
        f"{prepared.expression.shape[1]} features; classes={Counter(prepared.labels.tolist())}"
    )
    print(
        f"Expression range: {prepared.metadata['value_min']:.6g} to "
        f"{prepared.metadata['value_max']:.6g}; non-finite values: "
        f"{prepared.metadata['non_finite_count']}"
    )
    print(f"Outputs: {outputs}")


if __name__ == "__main__":
    main()
