import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_testing_configs(readout_name: str, size: str, n_qubits):
    command = [
        sys.executable,
        str(MIT_DIR / "quantum_testing_topconfigs_mit.py"),
        "--readout",
        readout_name,
        "--maxsize",
        size,
        "--n_qubits",
        n_qubits,
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


def run_testing_readout(readout_name: str, size: str):
    command = [
        sys.executable,
        str(MIT_DIR / "readout_layer_testing_topconfigs_mit.py"),
        "--readout",
        readout_name,
        "--maxsize",
        size,
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["linear", "rf", "svm_unscaled"]
    qubits_list = ["2", "3", "4", "5"]
    maxsize = ["50000"]
    for readout in readout_methods:
        for size in maxsize:
            print(f"Testing top configs for readout: {readout}")
            run_testing_readout(readout, size)
            for qubit in qubits_list:
                run_testing_configs(readout, size, qubit)

    print("All top configs testing is completed.")
