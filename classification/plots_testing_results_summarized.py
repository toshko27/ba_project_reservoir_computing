from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

metric_colors = {
    "Accuracy": "#0072B2",
    "Precision": "#56B4E9",
    "Recall": "#CC79A7",
    "F1-score": "#332288",
}

metrics = {
    "test_accuracy": "Accuracy",
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_f1": "F1-score",
}

readout_colors = {
    "Linear": "#0072B2",
    "Random Forest": "#56B4E9",
    "SVM": "#CC79A7",
    # "F1-score": "#332288",
}

readouts = {
    "f1_linear": "Linear",
    "f1_rf": "Random Forest",
    "f1_svm": "SVM",
    # "test_f1": "F1-score",
}


def norm(r):
    r = str(r).lower()
    if "svm" in r:
        return "SVM"
    if "linear" in r:
        return "Linear"
    if "rf" in r or "forest" in r:
        return "Random Forest"
    return None


def relabel_model(v):
    if str(v).isdigit():
        return f"{v} nodes"
    return str(v)


def make_plots(classical_path, quantum_path, outdir, prefix, title):
    c = pd.read_csv(classical_path)
    q = pd.read_csv(quantum_path)

    c["readout_norm"] = c["readout"].apply(norm)
    q["readout_norm"] = q["readout"].apply(norm)

    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    has_maxsize = "maxsize" in c.columns
    sizes = sorted(c["maxsize"].unique()) if has_maxsize else [None]
    paths = []

    for size in sizes:
        cs = c[c["maxsize"] == size] if has_maxsize else c
        qs = q[q["maxsize"] == size] if has_maxsize else q

        rows = []
        for node in sorted(cs["nodes"].unique()):
            sub = cs[cs["nodes"] == node]
            rec = {"model": f"{int(node)} nodes"}
            for col, lab in metrics.items():
                vals = sub[col].values
                rec[f"{lab}_mean"] = np.mean(vals)
                rec[f"{lab}_sem"] = np.std(vals, ddof=1) / np.sqrt(len(vals))
            rows.append(rec)

        rec = {"model": "Quantum"}
        for col, lab in metrics.items():
            vals = qs[col].values
            rec[f"{lab}_mean"] = np.mean(vals)
            rec[f"{lab}_sem"] = np.std(vals, ddof=1) / np.sqrt(len(vals))
        rows.append(rec)

        df = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(11.5, 6))
        x = np.arange(len(df))
        width = 0.18
        offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

        for i, metric in enumerate(metric_colors):
            bars = ax.bar(
                x + offsets[i],
                df[f"{metric}_mean"],
                width=width,
                color=metric_colors[metric],
                edgecolor="black",
                linewidth=0.6,
                yerr=df[f"{metric}_sem"],
                capsize=4,
                label=metric,
            )
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=4)

        ax.set_xticks(x)
        ax.set_xticklabels(df["model"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean score across readouts ± SEM")
        ax.set_xlabel("Model type")
        ax.set_title(title)
        # ax.set_title(title + (f" (dataset size = {size})" if size is not None else ""))

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(
            frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.10)
        )

        fig.tight_layout()

        suffix = f"maxsize_{size}" if size is not None else "all_data"
        path = outdir / f"{prefix}_nodes_labels_{suffix}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_dataset_results(
    classical_path, quantum_path, readout_path, outdir, prefix, title
):
    c = pd.read_csv(classical_path)
    q = pd.read_csv(quantum_path)
    r = pd.read_csv(readout_path)

    c["readout_norm"] = c["readout"].apply(norm)
    q["readout_norm"] = q["readout"].apply(norm)
    r["readout_norm"] = r["readout"].apply(norm)

    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    has_maxsize = "maxsize" in c.columns
    sizes = sorted(c["maxsize"].unique()) if has_maxsize else [None]
    paths = []

    for size in sizes:
        cs = c[c["maxsize"] == size] if has_maxsize else c
        qs = q[q["maxsize"] == size] if has_maxsize else q
        rs = r[r["maxsize"] == size] if has_maxsize else r

        rows = []
        for node in sorted(cs["nodes"].unique()):
            sub = cs[cs["nodes"] == node]
            rec = {"model": f"{int(node)} nodes"}
            for col, lab in readouts.items():
                f1_value = sub.loc[sub["readout_norm"] == lab, "test_f1"].iloc[0]
                rec[col] = f1_value
            rows.append(rec)

        rec = {"model": "Quantum"}
        for col, lab in readouts.items():
            f1_value = qs.loc[qs["readout_norm"] == lab, "test_f1"].iloc[0]
            rec[col] = f1_value
        rows.append(rec)

        rec = {"model": "Readout"}
        for col, lab in readouts.items():
            f1_value = rs.loc[rs["readout_norm"] == lab, "test_f1"].iloc[0]
            rec[col] = f1_value
        rows.append(rec)

        df = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(11.5, 6))
        x = np.arange(len(df))
        width = 0.25
        offsets = np.array([-1, 0, 1]) * width
        for i, (key, val) in enumerate(readouts.items()):
            bars = ax.bar(
                x + offsets[i],
                df[key],
                width=width,
                color=readout_colors[val],
                edgecolor="black",
                linewidth=0.6,
                label=val,
            )
            ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=4)

        ax.set_xticks(x)
        ax.set_xticklabels(df["model"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1-Score")
        ax.set_xlabel("Model type")
        ax.set_title(title)
        # ax.set_title(title + (f" (dataset size = {size})" if size is not None else ""))

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=True, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))

        fig.tight_layout()

        suffix = f"maxsize_{size}" if size is not None else "all_data"
        path = outdir / f"{prefix}_nodes_labels_{suffix}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return path


# mit = make_plots(
#     "heartbeats_mit_half/studies/classical_reservoir_mit_top_configs_testing_results.csv",
#     "heartbeats_mit_half/studies/quantum_reservoir_mit_top_configs_testing_results.csv",
#     "heartbeats_mit_half/studies/mit_summarized_results",
#     "mit",
#     "MIT Dataset: Average Readout Performance per Model",
# )

# bonn = make_plots(
#     "seizuredetect_bonn/studies/classical_reservoir_bonn_top_configs_testing_results.csv",
#     "seizuredetect_bonn/studies/quantum_reservoir_bonn_top_configs_testing_results.csv",
#     "seizuredetect_bonn/studies/bonn_summarized_results",
#     "bonn",
#     "Bonn Dataset: Average Readout Performance per Model",
# )

# ecg200 = make_plots(
#     "ecg200/studies/classical_reservoir_ecg200_top_configs_testing_results.csv",
#     "ecg200/studies/quantum_reservoir_ecg200_top_configs_testing_results.csv",
#     "ecg200/studies/mit_summarized_results",
#     "ecg200",
#     "ECG200 Dataset: Average Readout Performance per Model",
# )

incart = plot_dataset_results(
    classical_path="heartbeats_incart_half/studies/classical_reservoir_incart_top_configs_testing_results_fragmentation_05.csv",
    quantum_path="heartbeats_incart_half/studies/quantum_reservoir_incart_top_configs_testing_results_fragmentation_05.csv",
    readout_path="heartbeats_incart_half/studies/final_layer_incart_top_configs_testing_results_fragmentation_05.csv",
    outdir="heartbeats_incart_half/thesis_plots_results_section",
    prefix="incart_f1_scores_fragmentation_05",
    title="Incart Dataset: F1-Score per Model",
)

# mit = plot_dataset_results(
#     classical_path="heartbeats_mit_half/studies/classical_reservoir_mit_top_configs_testing_results_fragmentation_0125.csv",
#     quantum_path="heartbeats_mit_half/studies/quantum_reservoir_mit_top_configs_testing_results_fragmentation_0125.csv",
#     readout_path="heartbeats_mit_half/studies/final_layer_mit_top_configs_testing_results_fragmentation_0125.csv",
#     outdir="heartbeats_mit_half/thesis_plots_results_section",
#     prefix="mit_f1_scores_fragmentation_0125",
#     title="MIT Dataset: F1-Score per Model",
# )

# bonn = plot_dataset_results(
#     "seizuredetect_bonn/studies/classical_reservoir_bonn_top_configs_testing_results.csv",
#     "seizuredetect_bonn/studies/quantum_reservoir_bonn_top_configs_testing_results.csv",
#     "seizuredetect_bonn/studies/final_layer_bonn_top_configs_testing_results.csv",
#     "seizuredetect_bonn/thesis_plots_results_section",
#     "bonn_f1_scores",
#     "Bonn Dataset: F1-Score per Model",
# )

# ecg200 = plot_dataset_results(
#     "ecg200/studies/classical_reservoir_ecg200_top_configs_testing_results.csv",
#     "ecg200/studies/quantum_reservoir_ecg200_top_configs_testing_results.csv",
#     "ecg200/studies/final_layer_ecg200_top_configs_testing_results.csv",
#     "ecg200/thesis_plots_results_section",
#     "ecg200_f1_scores",
#     "ECG200 Dataset: F1-Score per Model",
# )
