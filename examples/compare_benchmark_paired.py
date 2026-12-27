"""Compare M6 variants with the four baselines on paired outer folds."""

import argparse
import csv
import json
from pathlib import Path

from agentfs.statistics import corrected_resampled_t_test, holm_adjust


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = []
    baselines = ("univariate_f_score", "hypergraph_centrality", "mrmr", "lasso")
    for path in sorted(args.directory.glob("GSE*.json")):
        if path.name.endswith((".partial.json", ".annotation_ids.json")):
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        selectors = report["selectors"]
        cohort_rows = []
        for variant in ("m6b", "m6c"):
            for baseline in baselines:
                first = selectors[variant]["fold_records"]
                second = selectors[baseline]["fold_records"]
                if len(first) != len(second):
                    raise ValueError("Unequal number of paired folds.")
                ratios = []
                for a, b in zip(first, second):
                    if (a["outer_train_indices"] != b["outer_train_indices"]
                            or a["outer_test_indices"] != b["outer_test_indices"]):
                        raise ValueError("Outer splits differ.")
                    ratios.append(len(a["outer_test_indices"]) / len(a["outer_train_indices"]))
                result = corrected_resampled_t_test(
                    [f["outer_balanced_accuracy"] for f in first],
                    [f["outer_balanced_accuracy"] for f in second],
                    test_train_ratio=sum(ratios) / len(ratios),
                )
                cohort_rows.append({
                    "dataset": report["dataset_id"], "variant": variant,
                    "baseline": baseline, "folds": len(first), **result,
                })
        for row, adjusted in zip(cohort_rows, holm_adjust([r["p_value"] for r in cohort_rows])):
            row["p_holm"] = adjusted
        rows.extend(cohort_rows)
    if not rows:
        raise SystemExit("No completed reports found.")
    with (args.directory / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
