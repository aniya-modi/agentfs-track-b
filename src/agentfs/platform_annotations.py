"""Manifest-backed, platform-specific microarray annotations.

Each manifest entry ties a GEO platform accession to its official annotation
source, organism, probe column, and gene-symbol column. The raw NCBI file is
downloaded only when explicitly requested and is cached locally.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bio_rag import load_probe_annotation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data/annotation/platforms.json"


@dataclass(frozen=True)
class PlatformAnnotation:
    platform_id: str
    title: str
    organism: str
    source: str
    source_release: str
    source_url: str
    path: Path
    probe_column: str
    gene_symbol_column: str


def _manifest_entries(manifest_path: str | Path = DEFAULT_MANIFEST) -> dict[str, dict[str, Any]]:
    manifest = Path(manifest_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    entries = payload.get("platforms")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Annotation manifest has no platform entries: {manifest}")
    return entries


def get_platform_annotation(
    platform_id: str,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    annotation_path: str | Path | None = None,
    download_missing: bool = False,
) -> PlatformAnnotation:
    """Resolve a platform annotation and optionally download its NCBI GEO file."""
    entries = _manifest_entries(manifest_path)
    try:
        normalized_platform = platform_id.strip().upper()
        entry = entries[normalized_platform]
    except KeyError as exc:
        supported = ", ".join(sorted(entries))
        raise ValueError(
            f"No registered annotation for platform {platform_id!r}. "
            f"Registered platforms: {supported}. Add a reviewed manifest entry first."
        ) from exc

    manifest = Path(manifest_path)
    resolved_path = (
        Path(annotation_path)
        if annotation_path is not None
        else (manifest.parent / entry["file"]).resolve()
    )
    source_url = str(entry["source_url"])
    if not resolved_path.is_file() and download_missing:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            source_url,
            headers={"User-Agent": "agentfs-track-b/0.1 (platform annotation retrieval)"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        resolved_path.write_bytes(content)

    return PlatformAnnotation(
        platform_id=normalized_platform,
        title=str(entry["title"]),
        organism=str(entry["organism"]),
        source=str(entry["source"]),
        source_release=str(entry["source_release"]),
        source_url=source_url,
        path=resolved_path,
        probe_column=str(entry["probe_column"]),
        gene_symbol_column=str(entry["gene_symbol_column"]),
    )


def load_registered_annotation(
    platform_id: str,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    annotation_path: str | Path | None = None,
    download_missing: bool = False,
    probe_column: str | None = None,
    gene_symbol_column: str | None = None,
) -> tuple[dict[str, list[str]], PlatformAnnotation, str | None]:
    """Load the registered mapping and return it with provenance and file hash."""
    spec = get_platform_annotation(
        platform_id,
        manifest_path=manifest_path,
        annotation_path=annotation_path,
        download_missing=download_missing,
    )
    if not spec.path.is_file():
        raise FileNotFoundError(
            f"Annotation for {spec.platform_id} is not cached at {spec.path}. "
            "Pass --download-annotation to retrieve the official GEO annotation."
        )
    mapping = load_probe_annotation(
        spec.path,
        probe_column=probe_column or spec.probe_column,
        gene_symbol_column=gene_symbol_column or spec.gene_symbol_column,
    )
    digest = hashlib.sha256(spec.path.read_bytes()).hexdigest()
    return mapping, spec, digest


def summarize_annotation_coverage(
    feature_ids: list[str], mapping: dict[str, list[str]]
) -> dict[str, Any]:
    """Return exact-ID mapping coverage counts without silently dropping probes."""
    mapped = [feature_id for feature_id in feature_ids if mapping.get(feature_id)]
    ambiguous = [feature_id for feature_id in mapped if len(mapping[feature_id]) > 1]
    total = len(feature_ids)
    return {
        "total_features": total,
        "mapped_features": len(mapped),
        "unmapped_features": total - len(mapped),
        "ambiguous_features": len(ambiguous),
        "coverage_fraction": len(mapped) / total if total else 0.0,
        "unmapped_feature_ids": [feature_id for feature_id in feature_ids if not mapping.get(feature_id)],
        "ambiguous_feature_ids": ambiguous,
    }
