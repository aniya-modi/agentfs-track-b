"""Summarize completed configured benchmarks without pooling cohorts."""

import argparse
import json
from pathlib import Path
from statistics import mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob("GSE*.json")):
        if path.name.endswith((".partial.json", ".annotation_ids.json")):
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = report["protocol"]["outer_splits_by_sample_id"]
        for name, result in report["selectors"].items():
            folds = result["fold_records"]
            if len(folds) != len(expected):
                raise ValueError(f"{path.name}: incomplete folds for {name}")
            for fold, split in zip(folds, expected):
                if (fold["outer_train_sample_ids"] != split["train"]
                        or fold["outer_test_sample_ids"] != split["test"]):
                    raise ValueError(f"{path.name}: split mismatch for {name}")
            row = {
                "dataset": report["dataset_id"],
                "platform": report["platform_id"],
                "selector": name,
                "accuracy": result["mean_accuracy"],
                "balanced_accuracy": result["mean_balanced_accuracy"],
                "macro_f1": result["mean_macro_f1"],
                "jaccard": result["jaccard_stability"],
                "nogueira": result["nogueira_stability"],
                "pathway_coverage": result["mean_pathway_coverage"],
                "mean_abs_correlation": result["mean_absolute_correlation"],
            }
            for key in ("c1", "c2", "c3"):
                values = [fold[key] for fold in folds if fold.get(key) is not None]
                row[key] = mean(values) if values else None
            rows.append(row)
    if not rows:
        raise SystemExit("No completed benchmark reports found.")
    columns = list(rows[0])
    import csv
    with (args.directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Multi-dataset benchmark",
        "",
        "Within-cohort nested CV. All selectors share the same outer splits within each dataset.",
        "Coverage is probe-incidence based. C1/C2/C3 are fractions of pathways hit by at least 1/2/3 selected probes.",
        "Repeated folds overlap and their standard deviations are not independent confidence intervals.",
        "",
        "| Dataset | Selector | Balanced accuracy | Macro-F1 | Jaccard | C1 | C2 | C3 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def fmt(value: float | None) -> str:
        return f"{value:.4f}" if value is not None else "—"
    for row in rows:
        lines.append("| " + " | ".join(
            [row["dataset"], row["selector"]] +
            [fmt(row[key]) for key in ("balanced_accuracy", "macro_f1", "jaccard", "c1", "c2", "c3")]
        ) + " |")
    (args.directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
