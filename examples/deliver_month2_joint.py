"""Exploratory Month 2 demo: variance screen, Knockoff, hypergraph, and Bio-RAG."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from agentfs.bio_rag import BioRAGClient, load_probe_annotation
from agentfs.cascade_filter import TwoStageKnockoffFilter
from agentfs.hypergraph_centrality import HypergraphPropagationSelector
from examples.run_month2_benchmark import build_kegg_incidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLUB_PATH = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
ANNOTATION_PATH = PROJECT_ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv"


def main() -> None:
    df = pd.read_csv(GOLUB_PATH, compression="gzip")
    y = (df["target"].astype(str) == "AML").astype(int).to_numpy()
    X_df = df.drop(columns=["target"])
    probe_ids = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    print(
        "=== 1. Exploratory variance screen + Knockoff filter "
        "(nominal Knockoff target q=0.10; no end-to-end FDR guarantee) ==="
    )
    knockoff_filter = TwoStageKnockoffFilter(fdr=0.10, stage1_k=250, min_features=40)
    knockoff_filter.fit(X, y)
    knockoff_indices = knockoff_filter.get_support(indices=True)
    fallback_indices = knockoff_filter.fallback_support_
    candidate_indices = np.sort(np.concatenate([knockoff_indices, fallback_indices]))
    candidate_probes = [probe_ids[i] for i in candidate_indices]
    print(
        f"Knockoff rejections: {len(knockoff_indices)}; separate fallback additions: "
        f"{len(fallback_indices)}; exploratory candidates used downstream: "
        f"{len(candidate_indices)} of {X.shape[1]} probes.\n"
    )

    print("=== 2. Sparse KEGG Hypergraph H & Spectral Node Centrality Ranking ===")
    X_candidates = X[:, candidate_indices]
    H_sub = build_kegg_incidence(candidate_probes)
    ranker = HypergraphPropagationSelector(H=H_sub, top_k=10, propagation_weight=0.4)
    ranker.fit(X_candidates, y)
    top_local = ranker.get_support(indices=True)
    top_probes = [candidate_probes[i] for i in top_local]
    print(f"Top 10 Topological Hypergraph Biomarker Probes: {top_probes}\n")

    print("=== 3. Bio-RAG Live NCBI / KEGG Pathway Resolution ===")
    email = os.environ.get("NCBI_EMAIL", "aastha007btcse23@igdtuw.ac.in")
    annotation = load_probe_annotation(
        ANNOTATION_PATH, probe_column="Probe Set ID", gene_symbol_column="Gene Symbol"
    )
    client = BioRAGClient(probe_to_gene=annotation, email=email)

    resolved_records = []
    for probe in top_probes:
        ctx = client.resolve_probe(probe, platform="GPL80")
        resolved_records.append(ctx.model_dump(mode="json"))
        print(
            f"  - {probe} -> status={ctx.status} | symbol={ctx.gene_symbol} | "
            f"pathways={len(ctx.pathways)}"
        )

    out_path = PROJECT_ROOT / "data/results/month2_joint_deliverable.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resolved_records, indent=2))
    print(f"\n✅ Month 2 Joint Deliverable saved to {out_path}")


if __name__ == "__main__":
    main()
