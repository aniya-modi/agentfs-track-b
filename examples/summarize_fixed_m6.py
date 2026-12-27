"""Summarize completed fixed M6 replication reports."""

import csv
import json
from pathlib import Path


def main():
    base = Path("data/results/fixed_m6")
    rows = []
    for name in ("Golub", "GSE42568", "GSE37250", "GSE2034", "GSE2603"):
        report = json.loads((base / f"{name}.json").read_text())
        if set(report["selectors"]) != {"f_score", "m6b", "m6c"}:
            raise ValueError(f"Incomplete replication for {name}")
        reference = report["selectors"]["f_score"]["folds"]
        for method, result in report["selectors"].items():
            for fold, expected in zip(result["folds"], reference):
                if (fold["outer_train_indices"] != expected["outer_train_indices"]
                        or fold["outer_test_indices"] != expected["outer_test_indices"]):
                    raise ValueError(f"Split mismatch in {name}")
            rows.append({"dataset": name, "method": method,
                         "balanced_accuracy": result["mean_balanced_accuracy"],
                         "macro_f1": result["mean_macro_f1"],
                         "jaccard": result["jaccard_stability"],
                         **dict(zip(("c1", "c2", "c3"), result["mean_c1_c2_c3"]))})
    with (base / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Fixed M6 replication", "",
             "Five outer folds repeated three times, three inner folds, k=50, lambda=0.5.",
             "C1/C2/C3 count probe hits, which can include duplicate genes.", "",
             "| Dataset | Method | Balanced accuracy | Macro-F1 | Jaccard | C1 | C2 | C3 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[k]) if isinstance(row[k], str)
                                     else f"{row[k]:.4f}" for k in row) + " |")
    (base / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
