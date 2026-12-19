import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_testing_configs(readout_name: str, nodes: str, size: str):
    command = [
        sys.executable,
        str(MIT_DIR / "classical_testing_topconfigs_mit.py"),
        "--readout",
        readout_name,
        "--nodes",
        nodes,
        "--maxsize",
        size,
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["linear", "rf", "svm_unscaled"]
    nodes_list = ["100", "300", "500"]
    maxsize = ["3000", "5000", "10000"]
    for readout in readout_methods:
        for nodes in nodes_list:
            for size in maxsize:
                print(f"Testing top configs for readout: {readout}")
                run_testing_configs(readout, nodes, size)

    print("All top configs testing is completed.")
