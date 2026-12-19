from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

METHOD_ORDER = [
    "Readout",
    "Classical_100",
    "Classical_300",
    "Classical_500",
    "Quantum",
]
READOUT_ORDER = ["Linear", "Random Forest", "SVM"]

METHOD_LABELS = {
    "Readout": "Readout",
    "Classical_100": "100 Nodes",
    "Classical_300": "300 Nodes",
    "Classical_500": "500 Nodes",
    "Quantum": "Quantum",
}

model_colors = {
    "Readout": "#0072B2",
    "100 Nodes": "#56B4E9",
    "300 Nodes": "#CC79A7",
    "500 Nodes": "#332288",
    "Quantum": "#009E73",
}


classical_path_original = [
    "ecg200/studies/classical_reservoir_ecg200_top_configs_testing_results.csv",
    "seizuredetect_bonn/studies/classical_reservoir_bonn_top_configs_testing_results.csv",
    "heartbeats_mit_half/studies/classical_reservoir_mit_top_configs_testing_results.csv",
]
quantum_path_original = [
    "ecg200/studies/quantum_reservoir_ecg200_top_configs_testing_results.csv",
    "seizuredetect_bonn/studies/quantum_reservoir_bonn_top_configs_testing_results.csv",
    "heartbeats_mit_half/studies/quantum_reservoir_mit_top_configs_testing_results.csv",
]
readout_path_original = [
    "ecg200/studies/final_layer_ecg200_top_configs_testing_results.csv",
    "seizuredetect_bonn/studies/final_layer_bonn_top_configs_testing_results.csv",
    "heartbeats_mit_half/studies/final_layer_mit_top_configs_testing_results.csv",
]

fragments = [2, 5, 25, 33, 125]
classical_fragmentation_paths = [
    f"heartbeats_mit_half/studies/classical_reservoir_mit_top_configs_testing_results_fragmentation_0{fragment}.csv"
    for fragment in fragments
]

quantum_fragmentation_paths = [
    f"heartbeats_mit_half/studies/quantum_reservoir_mit_top_configs_testing_results_fragmentation_0{fragment}.csv"
    for fragment in fragments
]

readout_fragmentation_paths = [
    f"heartbeats_mit_half/studies/final_layer_mit_top_configs_testing_results_fragmentation_0{fragment}.csv"
    for fragment in fragments
]

classical_paths = classical_path_original + classical_fragmentation_paths
quantum_paths = quantum_path_original + quantum_fragmentation_paths
readout_paths = readout_path_original + readout_fragmentation_paths


def norm(r):
    r = str(r).lower()
    if "svm" in r:
        return "SVM"
    if "linear" in r:
        return "Linear"
    if "rf" in r or "forest" in r:
        return "Random Forest"
    return None


def load_results(paths, prefix):
    df = pd.concat(
        [
            pd.read_csv(path).assign(experiment_id=f"{prefix}_{i:02d}")
            for i, path in enumerate(paths)
        ],
        ignore_index=True,
    )
    df["readout_norm"] = df["readout"].apply(norm)
    return df


def build_plot_df(c, q, r, metric="test_f1"):
    final = (
        r.groupby(["experiment_id", "maxsize", "readout_norm"], as_index=False)[metric]
        .mean()
        .assign(method="Readout")
    )

    quantum = (
        q.groupby(["experiment_id", "maxsize", "readout_norm"], as_index=False)[metric]
        .mean()
        .assign(method="Quantum")
    )

    classical = c.copy()
    classical["method"] = "Classical_" + classical["nodes"].astype(int).astype(str)

    classical = classical.groupby(
        ["experiment_id", "maxsize", "readout_norm", "method"], as_index=False
    )[metric].mean()

    df = pd.concat(
        [
            final[["experiment_id", "maxsize", "readout_norm", "method", metric]],
            quantum[["experiment_id", "maxsize", "readout_norm", "method", metric]],
            classical[["experiment_id", "maxsize", "readout_norm", "method", metric]],
        ],
        ignore_index=True,
    )

    df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    df["readout_norm"] = pd.Categorical(df["readout_norm"], READOUT_ORDER, ordered=True)

    return df


def plot_single_readout_boxplot(
    df, readout, outdir, metric="test_f1", y_label="F1-Score"
):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sub = df[df["readout_norm"] == readout].copy()

    data = [
        sub.loc[sub["method"] == method, metric].dropna().values
        for method in METHOD_ORDER
    ]

    labels = [METHOD_LABELS[m] for m in METHOD_ORDER]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    bp = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        widths=0.6,
    )

    for patch, method in zip(bp["boxes"], METHOD_ORDER):
        label = METHOD_LABELS[method]
        patch.set_facecolor(model_colors[label])
        patch.set_alpha(0.75)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.5)

    for whisker in bp["whiskers"]:
        whisker.set_color("black")
        whisker.set_linewidth(1.5)

    for cap in bp["caps"]:
        cap.set_color("black")
        cap.set_linewidth(1.5)

    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2.0)

    for mean in bp["means"]:
        mean.set_color("black")
        mean.set_linestyle("--")
        mean.set_linewidth(2.0)

    rng = np.random.default_rng(42)

    for i, (method, values) in enumerate(zip(METHOD_ORDER, data), start=1):
        label = METHOD_LABELS[method]
        jitter = rng.normal(i, 0.0, len(values))

        ax.scatter(
            jitter,
            values,
            color=model_colors[label],
            edgecolor="black",
            linewidth=0.4,
            s=40,
            alpha=0.9,
            zorder=3,
        )

    ax.set_ylim(0, 1)
    ax.set_ylabel(y_label)
    ax.set_xlabel("Model type")
    ax.set_title(f"{readout} readout: {y_label} across all datasets")

    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(
            facecolor="lightgray",
            edgecolor="black",
            label="Interquartile range (25th-75th percentile)",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=2,
            label="Median",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Mean",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="gray",
            markeredgecolor="black",
            markersize=7,
            linestyle="",
            label="Individual datasets",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        frameon=True,
    )

    fig.tight_layout()

    safe_name = readout.lower().replace(" ", "_").replace("/", "_")
    path = outdir / f"boxplot_{safe_name}_{metric}.png"

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path


if __name__ == "__main__":
    c = load_results(classical_paths, "all")
    q = load_results(quantum_paths, "all")
    r = load_results(readout_paths, "all")

    plot_df = build_plot_df(c, q, r, metric="test_accuracy")

    for readout in ["Linear", "Random Forest", "SVM"]:
        plot_single_readout_boxplot(
            plot_df,
            readout=readout,
            outdir="thesis_combined_results_plots",
            # metric="test_f1",
            # y_label="F1-Score",
            metric="test_accuracy",
            y_label="Accuracy",
        )
