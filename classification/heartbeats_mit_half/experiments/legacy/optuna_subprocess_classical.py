import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_optuna_study(readout_name: str, nodes: str):
    command = [
        sys.executable,
        str(MIT_DIR / "classical_optuna_cv_study_mit.py"),
        "--readout",
        readout_name,
        "--n-trials",
        "75",
        "--nodes",
        nodes,
        "--resume-existing-db",
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["linear_unscaled", "linear", "rf", "svm_scaled", "svm_unscaled"]
    readout_methods = ["svm_unscaled"]
    nodes_list = ["100", "300", "500"]
    for readout in readout_methods:
        for nodes in nodes_list:
            print(f"Running readout: {readout}, nodes: {nodes}")
            run_optuna_study(readout, nodes)

    print("All Optuna studies completed.")
