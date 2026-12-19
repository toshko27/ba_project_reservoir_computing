import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mit.paths import STUDY_DIR


def normalize_readout(name):
    name_l = str(name).lower()

    if "svm" in name_l:
        return "SVM"
    if "linear" in name_l:
        return "Linear"
    if "rf" in name_l or "forest" in name_l:
        return "Random Forest"

    return None


def main():
    classical_path = (
        STUDY_DIR / "classical_reservoir_mit_top_configs_testing_results.csv"
    )
    if not classical_path.exists():
        classical_path = STUDY_DIR / "unweighted_csv_files" / classical_path.name
    quantum_path = STUDY_DIR / "quantum_reservoir_mit_top_configs_testing_results.csv"

    df_classical = pd.read_csv(classical_path)
    df_quantum = pd.read_csv(quantum_path)

    df_classical["readout_merged"] = df_classical["readout"].apply(normalize_readout)
    df_quantum["readout_merged"] = df_quantum["readout"].apply(normalize_readout)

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

    output_dir = STUDY_DIR / "comparison_plots_testing_mit"
    output_dir.mkdir(exist_ok=True)

    maxsizes = sorted(df_classical["maxsize"].unique())
    readouts = ["Linear", "Random Forest", "SVM"]

    bar_width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width

    for maxsize in maxsizes:
        for readout in readouts:
            classical_sub = df_classical[
                (df_classical["maxsize"] == maxsize)
                & (df_classical["readout_merged"] == readout)
            ].copy()

            quantum_sub = df_quantum[
                (df_quantum["maxsize"] == maxsize)
                & (df_quantum["readout_merged"] == readout)
            ].copy()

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

            fig, ax = plt.subplots(figsize=(11, 5.5))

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
                f"{readout} Readout — Classical vs Quantum, dataset size = {maxsize}",
                fontsize=15,
            )

            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()

            fig.tight_layout()

            filename = f"{readout.lower().replace(' ', '_')}_maxsize_{maxsize}.png"

            save_path = output_dir / filename

            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)

    print(f"Saved plots to: {output_dir}")


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Plot historical MIT testing results."
    ).parse_args()
    main()
