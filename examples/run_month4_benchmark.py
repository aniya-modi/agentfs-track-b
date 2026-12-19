"""Compare hypergraph relevance propagation, mRMR, and LASSO on matched CV.

The Golub benchmark is used because it has GPL80 probe-to-gene annotations for
building the KEGG pathway incidence matrix. All selectors return a fixed 50
features and share the same repeated stratified outer splits and classifier.
"""

from __future__ import annotations

import json
import sys
import csv
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEGG_SNAPSHOT_PATH = PROJECT_ROOT / "data/reference/kegg_hsa_mapping_snapshot.json"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentfs.baseline_selectors import LassoSelector, MRMRSelector
from agentfs.evaluation import kuncheva_stability_index
from agentfs.hypergraph_centrality import HypergraphPropagationSelector

def build_kegg_incidence(probe_ids: list[str]):
    """Build H from the checked-in GPL80 annotation and KEGG REST mappings."""
    annotation_path = PROJECT_ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv"
    probe_symbols: dict[str, set[str]] = {}
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            probe = (row.get("Probe Set ID") or "").strip()
            symbols = (row.get("Gene Symbol") or "").strip()
            if probe and symbols:
                probe_symbols[probe] = {
                    item.strip().upper()
                    for item in re.split(r"\s*///\s*|\s*;\s*", symbols)
                    if item.strip()
                }
    if KEGG_SNAPSHOT_PATH.is_file():
        snapshot = json.loads(KEGG_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen("https://rest.kegg.jp/link/pathway/hsa", timeout=30) as resp:
            links_text = resp.read().decode().strip()
        with urllib.request.urlopen("https://rest.kegg.jp/list/hsa", timeout=30) as resp:
            genes_text = resp.read().decode().strip()
        snapshot = {
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "KEGG REST API",
            "endpoints": {
                "link_pathway_hsa": "https://rest.kegg.jp/link/pathway/hsa",
                "list_hsa": "https://rest.kegg.jp/list/hsa",
            },
            "link_pathway_hsa": links_text,
            "list_hsa": genes_text,
        }
        KEGG_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        KEGG_SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    links = snapshot["link_pathway_hsa"].splitlines()
    genes = snapshot["list_hsa"].splitlines()
    kegg_symbols: dict[str, set[str]] = {}
    for line in genes:
        parts = line.split("\t")
        if len(parts) >= 4:
            kegg_symbols[parts[0].strip()] = {
                symbol.strip().upper()
                for symbol in parts[3].split(";")[0].split(",")
                if symbol.strip()
            }
    symbol_pathways: dict[str, set[str]] = {}
    pathways: set[str] = set()
    for line in links:
        parts = line.split("\t")
        if len(parts) == 2:
            gene, pathway = parts[0].strip(), parts[1].strip()
            pathways.add(pathway)
            for symbol in kegg_symbols.get(gene, ()):
                symbol_pathways.setdefault(symbol, set()).add(pathway)
    pathway_index = {pathway: i for i, pathway in enumerate(sorted(pathways))}
    rows, cols = [], []
    for i, probe in enumerate(probe_ids):
        linked = set()
        for symbol in probe_symbols.get(probe, ()):
            linked.update(symbol_pathways.get(symbol, ()))
        for pathway in linked:
            rows.append(i)
            cols.append(pathway_index[pathway])
    from scipy import sparse
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(probe_ids), len(pathway_index)))


def main() -> None:
    data = pd.read_csv(PROJECT_ROOT / "data/processed/golub_processed.csv")
    y = (data.pop("target").astype(str) == "AML").astype(int).to_numpy()
    X = data.to_numpy(dtype=float)
    feature_ids = list(data.columns)
    print(f"Golub: {X.shape[0]} samples x {X.shape[1]} probes", flush=True)
    print("Building probe-by-KEGG incidence matrix...", flush=True)
    H = build_kegg_incidence(feature_ids)
    print(f"H: {H.shape}, {H.nnz} memberships", flush=True)
    if H.nnz == 0:
        raise RuntimeError("No probe-to-pathway memberships; hypergraph propagation cannot be evaluated.")

    factories = {
        "Hypergraph propagation": lambda: HypergraphPropagationSelector(
            H=H, top_k=50
        ),
        "mRMR": lambda: MRMRSelector(top_k=50),
        "LASSO": lambda: LassoSelector(top_k=50, C=1.0),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    report = {
        "dataset": "Golub",
        "dataset_shape": {"samples": int(X.shape[0]), "features": int(X.shape[1])},
        "design": {
            "outer_cv": "5-fold stratified CV repeated 3 times (15 splits)",
            "random_state": 42,
            "selected_features": 50,
            "feature_reduction_ratio": "1 - selected_features / input_features",
            "classifier": "StandardScaler + balanced LogisticRegression (C=1)",
            "hypergraph_propagation": "Iterative relevance propagation over a normalized hypergraph operator using GPL80-mapped KEGG pathways",
            "timing": "Per outer split, includes fitting preprocessing, selector and classifier, and held-out prediction",
        },
        "hypergraph": {"rows": int(H.shape[0]), "pathways": int(H.shape[1]), "memberships": int(H.nnz)},
        "kegg_snapshot": str(KEGG_SNAPSHOT_PATH.relative_to(PROJECT_ROOT)),
        "methods": {},
    }

    splits = list(cv.split(X, y))
    for name, factory in factories.items():
        print(f"Running {name}...", flush=True)
        fold_records = []
        selected_sets = []
        started = perf_counter()
        for fold_num, (train_idx, test_idx) in enumerate(splits, start=1):
            fold_started = perf_counter()
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("selector", clone(factory())),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X[train_idx], y[train_idx])
            pred = pipe.predict(X[test_idx])
            selected = pipe.named_steps["selector"].get_support(indices=True)
            selected_sets.append(np.asarray(selected, dtype=int))
            fold_records.append({
                "split": fold_num,
                "accuracy": float(accuracy_score(y[test_idx], pred)),
                "macro_f1": float(f1_score(y[test_idx], pred, average="macro")),
                "selected_feature_count": int(len(selected)),
                "feature_reduction_ratio": float(1.0 - len(selected) / X.shape[1]),
                "elapsed_seconds": float(perf_counter() - fold_started),
            })
            print(f"  split {fold_num}/15 complete", flush=True)

        total_time = perf_counter() - started
        report["methods"][name] = {
            "mean_accuracy": float(np.mean([r["accuracy"] for r in fold_records])),
            "std_accuracy": float(np.std([r["accuracy"] for r in fold_records])),
            "mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_records])),
            "std_macro_f1": float(np.std([r["macro_f1"] for r in fold_records])),
            "feature_reduction_ratio": float(np.mean([r["feature_reduction_ratio"] for r in fold_records])),
            "mean_split_wall_clock_seconds": float(np.mean([r["elapsed_seconds"] for r in fold_records])),
            "total_wall_clock_seconds": float(total_time),
            "kuncheva_stability": float(kuncheva_stability_index(selected_sets, X.shape[1])),
            "kuncheva_comparable_pairs": 105,
            "folds": fold_records,
        }
        summary = report["methods"][name]
        print(f"  Acc={summary['mean_accuracy']:.4f} ± {summary['std_accuracy']:.4f}; "
              f"Macro-F1={summary['mean_macro_f1']:.4f} ± {summary['std_macro_f1']:.4f}; "
              f"FRR={summary['feature_reduction_ratio']:.4f}; "
              f"mean split time={summary['mean_split_wall_clock_seconds']:.3f}s; "
              f"KSI={summary['kuncheva_stability']:.4f}", flush=True)

    output_path = PROJECT_ROOT / "data/results/month4_golub_15_split_benchmark.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
