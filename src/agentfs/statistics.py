"""Feature-selection stability and paired-comparison statistics."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range, t as student_t, wilcoxon


def nogueira_stability_index(selected_sets: Sequence[Sequence[int]], n_features: int) -> float:
    """Nogueira stability estimate for binary feature-selection matrices.

    Returns NaN when all sets are empty/full, where chance-corrected stability
    is undefined. Supports variable selected-set sizes.
    """
    if len(selected_sets) < 2 or n_features < 2:
        raise ValueError("Need at least two selected sets and two candidate features")
    matrix = np.zeros((len(selected_sets), n_features), dtype=float)
    for row, selected in enumerate(selected_sets):
        indices = np.asarray(selected, dtype=int)
        if np.any(indices < 0) or np.any(indices >= n_features):
            raise ValueError("selected feature index is outside the candidate universe")
        matrix[row, np.unique(indices)] = 1.0
    q = float(matrix.mean())
    denominator = q * (1.0 - q)
    if denominator == 0:
        return float("nan")
    variances = matrix.var(axis=0, ddof=1)
    return float(1.0 - variances.mean() / denominator)


def corrected_resampled_t_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    test_train_ratio: float,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Nadeau-Bengio corrected paired t comparison for repeated CV scores."""
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("paired score arrays must have equal 1D shape and at least two pairs")
    if test_train_ratio <= 0 or not 0 < confidence < 1:
        raise ValueError("test_train_ratio must be positive and confidence in (0, 1)")
    differences = a - b
    n = len(differences)
    mean = float(differences.mean())
    variance = float(differences.var(ddof=1))
    standard_error = float(np.sqrt((1.0 / n + test_train_ratio) * variance))
    if standard_error == 0:
        statistic = 0.0 if mean == 0 else float(np.sign(mean) * np.inf)
        p_value = 1.0 if mean == 0 else 0.0
        low = high = mean
    else:
        statistic = mean / standard_error
        p_value = float(2 * student_t.sf(abs(statistic), df=n - 1))
        critical = float(student_t.ppf(0.5 + confidence / 2, df=n - 1))
        low, high = mean - critical * standard_error, mean + critical * standard_error
    return {"mean_difference": mean, "standard_error": standard_error,
            "t_statistic": float(statistic), "degrees_freedom": float(n - 1),
            "p_value": p_value, "ci_low": float(low), "ci_high": float(high)}


def bootstrap_mean_ci(
    values: Sequence[float], *, confidence: float = 0.95,
    n_bootstrap: int = 10_000, random_state: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI over supplied evaluation units (e.g. outer splits)."""
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 2 or not 0 < confidence < 1 or n_bootstrap < 1:
        raise ValueError("invalid bootstrap inputs")
    rng = np.random.default_rng(random_state)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2
    return float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm family-wise adjusted p-values in original order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def friedman_with_posthoc(
    dataset_scores: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Friedman test over datasets plus paired Wilcoxon post-hoc with Holm correction.

    Mapping shape: dataset -> method -> one comparable aggregate score.
    """
    if len(dataset_scores) < 2:
        raise ValueError("Friedman comparison requires at least two datasets")
    methods = sorted(set.intersection(*(set(scores) for scores in dataset_scores.values())))
    if len(methods) < 3:
        raise ValueError("Friedman test requires at least three methods")
    matrix = np.asarray([[dataset_scores[d][m] for m in methods] for d in dataset_scores], float)
    result = friedmanchisquare(*(matrix[:, col] for col in range(matrix.shape[1])))
    pairs = list(combinations(range(len(methods)), 2))
    raw = []
    for i, j in pairs:
        try:
            p = float(wilcoxon(matrix[:, i], matrix[:, j], zero_method="wilcox").pvalue)
        except ValueError:
            p = 1.0
        raw.append(p)
    adjusted = holm_adjust(raw)
    mean_ranks = np.mean(rankdata(-matrix, axis=1, method="average"), axis=0)
    critical_difference = float(
        studentized_range.ppf(1 - 0.05, len(methods), np.inf)
        / np.sqrt(2)
        * np.sqrt(len(methods) * (len(methods) + 1) / (6 * len(dataset_scores)))
    )
    return {
        "methods": methods,
        "datasets": list(dataset_scores),
        "friedman_statistic": float(result.statistic),
        "friedman_p_value": float(result.pvalue),
        "mean_ranks": {m: float(rank) for m, rank in zip(methods, mean_ranks)},
        "nemenyi_critical_difference_approx": critical_difference,
        "posthoc_wilcoxon_holm": [
            {"method_a": methods[i], "method_b": methods[j], "p_value": raw[k], "p_adjusted_holm": adjusted[k]}
            for k, (i, j) in enumerate(pairs)
        ],
    }


def critical_difference_plot(
    dataset_scores: Mapping[str, Mapping[str, float]],
    output_path: str,
    *,
    title: str = "Critical-difference diagram",
) -> None:
    """Save a Nemenyi-style critical-difference rank diagram for datasets x methods."""
    import matplotlib.pyplot as plt

    summary = friedman_with_posthoc(dataset_scores)
    methods = summary["methods"]
    ranks = summary["mean_ranks"]
    cd = summary["nemenyi_critical_difference_approx"]
    ordered = sorted(methods, key=lambda method: ranks[method])
    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.25), 3.5))
    ax.set_xlim(len(methods) + 0.35, 0.65)
    ax.set_ylim(-0.4, 1.5)
    ax.set_yticks([])
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xlabel("Mean rank (lower is better)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    y_positions = np.linspace(0.15, 1.0, len(ordered))
    for method, ypos in zip(ordered, y_positions):
        rank = ranks[method]
        ax.plot(rank, ypos, "o", color="#1565c0")
        ax.text(rank + (0.08 if rank < (len(methods) + 1) / 2 else -0.08), ypos,
                f"{method} ({rank:.2f})",
                ha="left" if rank < (len(methods) + 1) / 2 else "right", va="center")
    y = 1.32
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            if abs(ranks[left] - ranks[right]) <= cd:
                ax.plot([ranks[left], ranks[right]], [y, y], color="#555", linewidth=2)
                y -= 0.045
    ax.text(0.02, 0.97, f"Approx. Nemenyi CD = {cd:.2f}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
