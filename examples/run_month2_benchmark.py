"""Run leakage-safe 3x5 repeated nested CV + stability benchmark on Golub Hu6800."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import SelectKBest, f_classif

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.bio_rag import load_probe_annotation
from agentfs.evaluation import (
    jaccard_stability_index,
    kuncheva_stability_index,
    run_repeated_nested_cv,
)
from agentfs.hypergraph_experiments import BioStatSoftRedundancySelector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLUB_PATH = PROJECT_ROOT / "data/reference/golub_hu6800.csv.gz"
ANNOTATION_PATH = PROJECT_ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv"


def build_kegg_incidence(probe_ids: list[str]) -> sparse.csr_matrix:
    """Construct binary probe-by-KEGG-pathway incidence matrix H using GPL80 mapping."""
    annotation = load_probe_annotation(
        ANNOTATION_PATH,
        probe_column="Probe Set ID",
        gene_symbol_column="Gene Symbol",
    )

    # Fetch human KEGG pathway -> NCBI gene ID links and NCBI -> symbol table
    with urllib.request.urlopen("https://rest.kegg.jp/link/pathway/hsa", timeout=20) as resp:
        link_lines = resp.read().decode("utf-8").strip().splitlines()

    with urllib.request.urlopen("https://rest.kegg.jp/list/hsa", timeout=20) as resp:
        gene_lines = resp.read().decode("utf-8").strip().splitlines()

    kegg_id_to_symbols: dict[str, set[str]] = {}
    for line in gene_lines:
        parts = line.split("\t")
        if len(parts) >= 4:
            kegg_id = parts[0].strip()
            symbols = {s.strip().upper() for s in parts[3].split(";")[0].split(",")}
            kegg_id_to_symbols[kegg_id] = symbols

    symbol_to_pathways: dict[str, set[str]] = {}
    all_pathways: set[str] = set()
    for line in link_lines:
        parts = line.split("\t")
        if len(parts) == 2:
            kegg_id, pathway_id = parts[0].strip(), parts[1].strip()
            all_pathways.add(pathway_id)
            for sym in kegg_id_to_symbols.get(kegg_id, ()):
                symbol_to_pathways.setdefault(sym, set()).add(pathway_id)

    pathway_list = sorted(all_pathways)
    pathway_idx = {pid: idx for idx, pid in enumerate(pathway_list)}

    rows, cols = [], []
    for row_idx, probe in enumerate(probe_ids):
        symbols = annotation.get(probe, ())
        matched_pathways: set[str] = set()
        for sym in symbols:
            matched_pathways.update(symbol_to_pathways.get(sym.upper(), ()))
        for pid in matched_pathways:
            rows.append(row_idx)
            cols.append(pathway_idx[pid])

    data = np.ones(len(rows), dtype=float)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(probe_ids), len(pathway_list)))


def main() -> None:
    df = pd.read_csv(GOLUB_PATH, compression="gzip")
    y = (df["target"].astype(str) == "AML").astype(int).to_numpy()
    X_df = df.drop(columns=["target"])
    probe_ids = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    print(f"Loaded Golub reference: {X.shape[0]} samples x {X.shape[1]} probes")
    print("Building KEGG pathway hypergraph incidence matrix H...")
    H = build_kegg_incidence(probe_ids)
    print(f"Constructed H: {H.shape[0]} probes x {H.shape[1]} KEGG pathways ({H.nnz} memberships)\n")

    experiments = [
        (
            "Univariate F-score (Baseline)",
            lambda: SelectKBest(score_func=f_classif, k=50),
            {"selector__k": [50, 100], "classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "MI-prefiltered mRMR-MID (Max-Relevance Min-Redundancy)",
            lambda: MRMRSelector(top_k=50, candidate_pool=500),
            {"selector__top_k": [50, 100], "classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "L1-LASSO Sparse Selector",
            lambda: LassoSelector(top_k=50, C=1.0),
            {"selector__top_k": [50, 100], "selector__C": [0.5, 1.0], "classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "BioStat Soft-Redundancy Hypergraph",
            lambda: BioStatSoftRedundancySelector(H=H, top_k=50, alpha=0.5, gamma=0.25),
            {
                "selector__top_k": [50, 100],
                "selector__alpha": [0.25, 0.5, 0.75],
                "selector__gamma": [0.0, 0.25],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
    ]

    summary_rows = []
    for name, factory, grid in experiments:
        print(f"Running 3x5 nested CV for: {name} ...")
        res = run_repeated_nested_cv(
            X, y, selector_factory=factory, param_grid=grid, n_splits=5, n_repeats=3, inner_splits=3
        )
        # Compute fixed-k=50 Kuncheva stability across the 15 outer folds
        fixed_pipe_res = run_repeated_nested_cv(
            X,
            y,
            selector_factory=factory,
            param_grid={k: v for k, v in grid.items() if not k.endswith("__k") and not k.endswith("__top_k")},
            n_splits=5,
            n_repeats=3,
            inner_splits=3,
        )
        k_stab = kuncheva_stability_index(fixed_pipe_res["selected_indices"], n_total_features=X.shape[1])

        summary_rows.append(
            {
                "Method": name,
                "Accuracy": f"{res['mean_accuracy']:.4f} ± {res['std_accuracy']:.4f}",
                "Balanced Acc": f"{res['mean_balanced_accuracy']:.4f} ± {res['std_balanced_accuracy']:.4f}",
                "Macro F1": f"{res['mean_macro_f1']:.4f} ± {res['std_macro_f1']:.4f}",
                "Jaccard (Tuned)": f"{res['jaccard_stability']:.4f}",
                "Kuncheva (k=50)": f"{k_stab:.4f}",
            }
        )

    results_df = pd.DataFrame(summary_rows)
    print("\n================ MONTH 2 REPEATED NESTED-CV & STABILITY BENCHMARK ================")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
