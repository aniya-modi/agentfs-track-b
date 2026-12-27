"""Audit saved benchmark panels using distinct mapped gene symbols."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from agentfs.bio_rag import load_probe_annotation
from agentfs.kegg import build_gene_pathway_memberships
from agentfs.platform_annotations import load_registered_annotation


def panel_coverage(probes, mapping, pathways, *, include_ambiguous=False):
    """Count each gene once per pathway, with a fixed cohort pathway universe."""
    def genes(probe):
        symbols = {str(g).strip().upper() for g in mapping.get(probe, []) if str(g).strip()}
        return symbols if include_ambiguous or len(symbols) == 1 else set()

    universe = {p for probe in mapping for g in genes(probe) for p in pathways.get(g, ())}
    selected = {g for probe in probes for g in genes(probe)}
    counts = {}
    for gene in selected:
        for pathway in pathways.get(gene, ()):
            if pathway in universe:
                counts[pathway] = counts.get(pathway, 0) + 1
    return {
        "unique_genes": len(selected),
        "available_pathways": len(universe),
        **{f"c{k}": sum(v >= k for v in counts.values()) / len(universe) if universe else 0.0
           for k in (1, 2, 3)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    pathways, hashes = build_gene_pathway_memberships()
    rows = []
    for path in sorted(args.directory.glob("GSE*.json")):
        if path.name.endswith((".partial.json", ".annotation_ids.json")):
            continue
        report = json.loads(path.read_text())
        spec = load_registered_annotation(report["platform_id"])[1]
        mapping = load_probe_annotation(spec.path, probe_column=spec.probe_column,
                                        gene_symbol_column=spec.gene_symbol_column)
        # Use only probes in the measured dataset to define available pathways.
        config_path = Path("data/processed") / report["dataset_id"] / "dataset.json"
        import pandas as pd
        config = json.loads(config_path.read_text())
        columns = pd.read_csv(config_path.parent / config["expression_file"], sep="\t", nrows=0).columns
        probe_ids = [str(p) for p in columns if p != config.get("sample_id_column", "sample_id")]
        mapping = {p: mapping[p] for p in probe_ids if p in mapping}
        for method, result in report["selectors"].items():
            for policy in (False, True):
                panels = [panel_coverage(f["selected_probe_ids"], mapping, pathways,
                                         include_ambiguous=policy)
                          for f in result["fold_records"]]
                rows.append({"dataset": report["dataset_id"], "selector": method,
                             "ambiguity_policy": "include_all" if policy else "unique_only",
                             "folds": len(panels),
                             **{key: mean(p[key] for p in panels) for key in panels[0]}})
    if not rows:
        raise SystemExit("No completed reports.")
    with (args.directory / "distinct_gene_coverage.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.directory / "distinct_gene_coverage_metadata.json").write_text(json.dumps({
        "pathway_snapshot_sha256": hashes,
        "primary_policy": "unique_only",
        "denominator": "pathways reachable from measured probes under the stated ambiguity policy",
        "aggregation": "mean across outer folds",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
