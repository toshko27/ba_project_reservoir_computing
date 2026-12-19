"""Paired reservoir-seed comparisons and classification boxplots."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import permutation_test


def compare_sizes(results):
    """Test size pairs within each panel, correcting across the whole figure."""
    # Compare selected configurations, pairing runs by their shared reservoir seed.
    rng = np.random.default_rng(42)
    comparisons = []
    for (model, family), group in results.groupby(["model", "family"]):
        paired = group.pivot(index="reservoir_seed", columns="size", values="test_f1")
        if len(paired) < 2 or not np.isfinite(paired.to_numpy()).all():
            raise ValueError(
                f"{model} {family}: need complete, finite scores for matching seeds"
            )
        for size_a, size_b in combinations(sorted(paired.columns), 2):
            differences = (paired[size_b] - paired[size_a]).to_numpy()
            test = permutation_test(
                (differences,),
                np.mean,
                permutation_type="samples",
                alternative="two-sided",
                n_resamples=99_999,
                batch=2048,
                rng=rng,
            )
            comparisons.append(
                {
                    "model": model,
                    "family": family,
                    "size_a": size_a,
                    "size_b": size_b,
                    "n_pairs": len(paired),
                    "mean_f1_difference_b_minus_a": differences.mean(),
                    "p_value": test.pvalue,
                }
            )

    significance = pd.DataFrame(comparisons)
    # Holm correction across all comparisons in the figure.
    p_values = significance["p_value"].to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p_values[order] * np.arange(len(p_values), 0, -1))
    )
    significance["p_holm"] = adjusted
    significance["label"] = significance["p_holm"].map(
        lambda p: (
            "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        )
    )
    return significance


def plot_seed_robustness(
    results,
    significance,
    title,
    *,
    model_sizes=None,
    ylabel="Test Macro F1",
    ylim=None,
    bracket=None,
    yticks=None,
    complete=True,
):
    """Draw all six panels. Bracket offset, spacing and cap are in F1 units."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    fig.subplots_adjust(top=0.90, bottom=0.16, hspace=0.35, wspace=0.18)
    np.random.seed(42)
    plot_families = ("Linear", "Random Forest", "SVM")
    colors = {"CR": "#4477AA", "QRC": "#EE9944"}
    y_min = max(0, results["test_f1"].min() - 0.04)
    y_max = results["test_f1"].max()
    step = max((y_max - y_min) * 0.10, 0.01)
    significant_tests = significance[significance["p_holm"] < 0.05]
    max_annotations = significant_tests.groupby(["model", "family"]).size()
    levels = int(max_annotations.max()) if len(max_annotations) else 0

    if ylim is None:
        ylim = (y_min, y_max + step * (levels + 1))
    if bracket is None:
        bracket = (step * 0.5, step, step * 0.2)
    offset, spacing, cap = bracket

    for row, model in enumerate(("CR", "QRC")):
        sizes = sorted(results.loc[results["model"] == model, "size"].unique())
        if model_sizes is not None:
            sizes = list(model_sizes[model])
        for col, family in enumerate(plot_families):
            ax = axes[row, col]
            group = results[(results["model"] == model) & (results["family"] == family)]
            counts = group["size"].value_counts()
            box_data = group[group["size"].map(counts) >= 2]
            if not box_data.empty:
                sns.boxplot(
                    data=box_data,
                    x="size",
                    y="test_f1",
                    order=sizes,
                    color=colors[model],
                    width=0.55,
                    fliersize=0,
                    ax=ax,
                )
            if group.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No completed evaluations",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_xlim(-0.5, len(sizes) - 0.5)
            else:
                sns.stripplot(
                    data=group,
                    x="size",
                    y="test_f1",
                    order=sizes,
                    color="black",
                    alpha=0.35,
                    size=2.5,
                    jitter=0.12,
                    ax=ax,
                )
            ax.set_xticks(range(len(sizes)), [str(size) for size in sizes])
            ax.set_title(f"{model} · {family}", y=1.02)
            ax.set_xlabel("Nodes" if model == "CR" else "Qubits")
            ax.set_ylabel(ylabel if col == 0 else "")
            panel_tests = significant_tests[
                (significant_tests["model"] == model)
                & (significant_tests["family"] == family)
            ].copy()
            panel_tests["span"] = panel_tests["size_b"] - panel_tests["size_a"]
            panel_tests = panel_tests.sort_values(["span", "size_a"])
            for level, test in enumerate(panel_tests.itertuples()):
                left, right = sizes.index(test.size_a), sizes.index(test.size_b)
                height = group["test_f1"].max() + offset + spacing * level
                ax.plot(
                    [left, left, right, right],
                    [height, height + cap, height + cap, height],
                    color="black",
                    linewidth=0.8,
                    clip_on=True,
                )
                ax.text(
                    (left + right) / 2,
                    height + cap,
                    test.label,
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    clip_on=True,
                )

    axes[0, 0].set_ylim(*ylim)
    if yticks is not None:
        axes[0, 0].set_yticks(yticks)
    fig.suptitle(title)
    fig.text(
        0.5,
        0.025,
        (
            "Paired permutation tests · Holm-adjusted p-values · * p < 0.05    ** p < 0.01    *** p < 0.001"
            if complete
            else "Points show the completed evaluations."
        ),
        ha="center",
        fontsize=10,
    )
    return fig
