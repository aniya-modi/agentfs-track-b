"""Run the symbol-only Ollama selector on Golub when a local model is available."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentfs.baseline_selectors import GeneSymbolLLMSelector, OllamaGeneSymbolScorer
from agentfs.evaluation import run_repeated_nested_cv


def main() -> None:
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        tags = requests.get(f"{base_url}/api/tags", timeout=5).json()
    except requests.RequestException as exc:
        raise SystemExit(
            f"Ollama is not reachable at {base_url}. Start Ollama and pull {model!r}, "
            "then rerun this script."
        ) from exc
    available = {item.get("name") for item in tags.get("models", [])}
    if model not in available and f"{model}:latest" not in available:
        raise SystemExit(f"Model {model!r} is not installed in Ollama. Available: {sorted(available)}")

    frame = pd.read_csv(ROOT / "data/processed/golub_processed.csv")
    y = (frame.pop("target").astype(str) == "AML").astype(int).to_numpy()
    annotation = pd.read_csv(
        ROOT / "data/annotation/gpl80_probe_to_gene_symbol.tsv", sep="\t", dtype=str
    ).set_index("Probe Set ID")["Gene Symbol"]
    symbols = annotation.reindex(frame.columns).fillna("").str.strip()
    valid = symbols.ne("").to_numpy()
    X = frame.loc[:, valid].to_numpy(dtype=float)
    feature_ids = frame.columns[valid].astype(str).tolist()
    symbols = symbols[valid].tolist()
    scorer = OllamaGeneSymbolScorer(model=model, base_url=base_url, batch_size=40)

    result = run_repeated_nested_cv(
        X, y,
        selector_factory=lambda: GeneSymbolLLMSelector(symbols, scorer, top_k=50),
        param_grid={"selector__top_k": [50], "classifier__C": [1.0]},
        n_splits=5, n_repeats=3, inner_splits=3,
        random_state=42, feature_ids=feature_ids,
    )
    report = {
        "status": "completed",
        "method": "symbol-only Ollama knowledge scorer",
        "model": model,
        "dataset": "Golub",
        "features_with_symbols": len(symbols),
        "distinct_gene_symbols": len(set(symbols)),
        "selection_uses_expression_or_labels": False,
        "evaluation": result,
        "note": "This tests a label-blind prior ranking, not a sample-specific supervised LLM agent.",
    }
    output = ROOT / "data/results/llm_select_golub.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {output.relative_to(ROOT)}")
    print(json.dumps({k: result[k] for k in ("mean_accuracy", "mean_balanced_accuracy", "mean_macro_f1", "mean_runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
