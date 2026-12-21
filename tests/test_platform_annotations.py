"""Platform registry checks using a small public GPL570 record sample."""

import gzip
from pathlib import Path

import pytest

from agentfs import kegg
from agentfs.bio_rag import load_probe_annotation
from agentfs.platform_annotations import (
    get_platform_annotation,
    load_registered_annotation,
    summarize_annotation_coverage,
)

ROOT = Path(__file__).resolve().parents[1]
GPL570_FIXTURE = ROOT / "data/annotation/fixtures/gpl570_annotation_sample.tsv"


def test_gpl570_registry_uses_its_own_platform_columns_and_identity():
    mapping, spec, digest = load_registered_annotation(
        "GPL570",
        annotation_path=GPL570_FIXTURE,
    )

    assert spec.platform_id == "GPL570"
    assert "U133 Plus 2.0" in spec.title
    assert spec.probe_column == "ID"
    assert spec.gene_symbol_column == "Gene symbol"
    assert "2016" in spec.source_release
    assert spec.source_url.endswith("GPL570/annot/GPL570.annot.gz")
    assert mapping["1007_s_at"] == ["DDR1"]
    assert mapping["1552263_at"] == ["MAPK1"]
    assert len(digest) == 64


def test_gpl570_coverage_reports_unmapped_and_multi_symbol_probes():
    coverage = summarize_annotation_coverage(
        ["1007_s_at", "1552263_at", "missing_at"],
        {"1007_s_at": ["DDR1"], "1552263_at": ["MAPK1", "MAPK1-AS1"]},
    )

    assert coverage["total_features"] == 3
    assert coverage["mapped_features"] == 2
    assert coverage["unmapped_features"] == 1
    assert coverage["ambiguous_features"] == 1
    assert coverage["coverage_fraction"] == pytest.approx(2 / 3)
    assert coverage["unmapped_feature_ids"] == ["missing_at"]


def test_gpl96_registry_loads_official_platform_annotation():
    mapping, spec, digest = load_registered_annotation("GPL96")

    assert spec.platform_id == "GPL96"
    assert "U133A" in spec.title
    assert spec.probe_column == "ID"
    assert spec.gene_symbol_column == "Gene symbol"
    assert spec.source_url.endswith("GPL96/annot/GPL96.annot.gz")
    assert mapping["1053_at"] == ["RFC2"]
    assert len(digest) == 64


def test_unknown_platform_requires_reviewed_registry_entry():
    with pytest.raises(ValueError, match="No registered annotation"):
        get_platform_annotation("GPL-UNKNOWN")


def test_ncbi_gzip_annotation_skips_comment_preamble(tmp_path):
    annotation_path = tmp_path / "GPL570.annot.gz"
    with gzip.open(annotation_path, "wt", encoding="utf-8") as stream:
        stream.write("^Annotation\n!Annotation_date = Aug 09 2016\n")
        stream.write("#ID = ID from Platform data table\n!platform_table_begin\n")
        stream.write("ID\tGene symbol\n1007_s_at\tDDR1\n")

    mapping = load_probe_annotation(
        annotation_path,
        probe_column="ID",
        gene_symbol_column="Gene symbol",
    )

    assert mapping == {"1007_s_at": ["DDR1"]}


def test_gpl570_probe_ids_reach_pathway_incidence(monkeypatch, tmp_path):
    response_text = {
        "link_pathway_hsa.tsv": "hsa:1\tpath:hsa04012\nhsa:4\tpath:hsa04010\n",
        "list_hsa.tsv": (
            "hsa:1\tgene\t1..2\tDDR1; example\n"
            "hsa:2\tgene\t3..4\tRFC2; example\n"
            "hsa:3\tgene\t5..6\tHSPA6; example\n"
            "hsa:4\tgene\t7..8\tMAPK1; example\n"
        ),
    }

    def fake_read_or_download(_cache_dir, filename, _url):
        return response_text[filename], f"hash-{filename}"

    monkeypatch.setattr(kegg, "_read_or_download", fake_read_or_download)
    probe_ids = ["1007_s_at", "1053_at", "117_at", "1552263_at", "1552264_a_at"]
    incidence, hashes = kegg.build_kegg_incidence(
        probe_ids,
        annotation_path=GPL570_FIXTURE,
        cache_dir=tmp_path,
        probe_column="ID",
        gene_symbol_column="Gene symbol",
    )

    assert incidence.shape == (5, 2)
    assert incidence.nnz == 3
    assert incidence[0, 1] == 1
    assert incidence[3, 0] == incidence[4, 0] == 1
    assert len(hashes) == 2
