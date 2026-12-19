from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

classical_path = "classical_reservoir_bonn_top_configs_testing_results.csv"
quantum_path = "quantum_reservoir_bonn_top_configs_testing_results.csv"

df_classical = pd.read_csv(classical_path)
df_quantum = pd.read_csv(quantum_path)


def normalize_readout(name):
    name_l = str(name).lower()

    if "svm" in name_l:
        return "SVM"
    if "linear" in name_l:
        return "Linear"
    if "forest" in name_l or "rf" in name_l:
        return "Random Forest"

    return None


df_classical["readout_merged"] = df_classical["readout"].apply(normalize_readout)

df_quantum["readout_merged"] = df_quantum["readout"].apply(normalize_readout)

# keep only supported readouts
df_classical = df_classical[df_classical["readout_merged"].notna()].copy()

df_quantum = df_quantum[df_quantum["readout_merged"].notna()].copy()

if "nodes" not in df_quantum.columns:
    if "n_qubits" in df_quantum.columns:
        df_quantum["nodes"] = df_quantum["n_qubits"]
    else:
        df_quantum["nodes"] = "Quantum"

metrics = {
    "test_accuracy": "Accuracy",
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_f1": "F1-score",
}

cmap = plt.cm.hot
colors = cmap(np.linspace(0.25, 0.85, len(metrics)))

bar_width = 0.18
offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width

output_dir = Path("comparison_plots_testing_bonn")
output_dir.mkdir(exist_ok=True)
readouts = ["Linear", "Random Forest", "SVM"]

for readout in readouts:
    classical_sub = df_classical[df_classical["readout_merged"] == readout].copy()

    quantum_sub = df_quantum[df_quantum["readout_merged"] == readout].copy()

    if len(classical_sub) == 0:
        continue

    classical_sub = classical_sub.sort_values("nodes")

    combined = classical_sub.copy()

    if len(quantum_sub) > 0:
        quantum_row = quantum_sub.iloc[[0]].copy()
        quantum_row["nodes"] = "Quantum"

        combined = pd.concat(
            [combined, quantum_row],
            ignore_index=True,
        )

    x = np.arange(len(combined))

    fig, ax = plt.subplots(figsize=(12, 5.8))

    for idx, ((metric_col, metric_label), offset) in enumerate(
        zip(metrics.items(), offsets)
    ):
        bars = ax.bar(
            x + offset,
            combined[metric_col],
            width=bar_width,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.8,
            label=metric_label,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8,
        )

    labels = [str(v) for v in combined["nodes"]]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1)

    ax.set_xlabel("Classical Reservoir Nodes / Quantum")
    ax.set_ylabel("Score")

    ax.set_title(
        f"{readout} Readout — Classical vs Quantum",
        fontsize=15,
    )

    ax.grid(True, axis="y", alpha=0.3)

    ax.legend()

    fig.tight_layout()

    save_path = output_dir / f"{readout.lower().replace(' ', '_')}_comparison.png"

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

print(f"Saved plots to: {output_dir}")
