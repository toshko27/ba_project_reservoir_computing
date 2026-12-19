import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_optuna_study(readout_name: str, nodes: int = 100, maxsize: int = 3000):
    command = [
        sys.executable,
        str(MIT_DIR / "classical_testing_topconfigs_mit.py"),
        "--readout",
        readout_name,
        "--nodes",
        str(nodes),
        "--maxsize",
        str(maxsize),
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["linear", "rf", "svm_scaled"]
    maxsizes = [50000]
    nodes_numbers = [100, 300, 500]
    for readout in readout_methods:
        for nodes in nodes_numbers:
            for maxs in maxsizes:
                print(
                    f"Running Optuna study for readout: {readout} with {nodes} nodes and {maxs}"
                )
                run_optuna_study(readout, nodes, maxs)

    print("All Fragmenation studies completed.")
