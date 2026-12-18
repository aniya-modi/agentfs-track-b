"""Exploratory global-null calibration for the Knockoff cascade.

This simulation checks one known Gaussian-X setting; it cannot establish an
FDR guarantee for real datasets or for a misspecified Gaussian model-X sampler.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentfs.cascade_filter import TwoStageKnockoffFilter


def wilson_interval(successes: int, trials: int) -> list[float]:
    if trials == 0:
        return [float("nan"), float("nan")]
    z = float(norm.ppf(0.975))
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return [float(max(0, center - half)), float(min(1, center + half))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--output", type=Path, default=ROOT / "data/results/knockoff_null_calibration.json")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")

    rng = np.random.default_rng(args.seed)
    p, n = 60, 240
    covariance = 0.35 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    settings = {"same_data_screen": 0.0, "independent_screen": 0.30}
    outcomes = {name: {"any_rejection": 0, "rejections": 0, "errors": []}
                for name in settings}

    for rep in range(args.reps):
        X = rng.multivariate_normal(np.zeros(p), covariance, size=n)
        y = np.tile([0, 1], n // 2)
        rng.shuffle(y)  # complete global null: labels are independent of X
        for name, screen_fraction in settings.items():
            try:
                selector = TwoStageKnockoffFilter(
                    fdr=0.10, stage1_k=30, min_features=0,
                    screen_fraction=screen_fraction, random_state=args.seed + rep,
                ).fit(X, y)
                count = len(selector.get_support(indices=True))
                outcomes[name]["rejections"] += count
                outcomes[name]["any_rejection"] += int(count > 0)
            except Exception as exc:  # record failed repetitions; never hide failure
                outcomes[name]["errors"].append({"rep": rep, "error": repr(exc)})

    for name, result in outcomes.items():
        completed = args.reps - len(result["errors"])
        result["completed_repetitions"] = completed
        result["empirical_global_null_fdr"] = (
            result["any_rejection"] / completed if completed else None
        )
        result["wilson_95_ci"] = wilson_interval(result["any_rejection"], completed)
        result["mean_rejections"] = result["rejections"] / completed if completed else None

    report = {
        "status": "exploratory_simulation_not_a_formal_guarantee",
        "design": {
            "repetitions": args.reps,
            "n": n,
            "p": p,
            "X": "multivariate Gaussian with AR(1) correlation 0.35",
            "y": "balanced labels independently shuffled from X (global null)",
            "knockoff_q": 0.10,
            "stage1_candidates": 30,
            "interpretation": "Under the global null, FDR equals the probability of at least one rejection.",
        },
        "settings": outcomes,
        "limitation": (
            "This finite simulation only probes the stated synthetic distribution. "
            "It does not verify model-X assumptions or establish FDR control on biological data."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
