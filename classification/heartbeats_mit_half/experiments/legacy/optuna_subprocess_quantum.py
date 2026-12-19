import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_optuna_study(readout_name: str, n_qubits: str):
    command = [
        sys.executable,
        str(MIT_DIR / "quantum_optuna_cv_study_mit.py"),
        "--readout",
        readout_name,
        "--n-trials",
        "75",
        "--n-qubits",
        n_qubits,
        "--resume-existing-db",
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["linear_unscaled", "linear", "rf", "svm_scaled", "svm_unscaled"]
    readout_methods = ["svm_scaled", "svm_unscaled"]
    qubit_list = ["2", "3", "4", "5"]
    for readout in readout_methods:
        for n_qubits in qubit_list:
            print(f"Testing top configs for readout: {readout}")
            print(f"Nodes :{n_qubits}")
            run_optuna_study(readout, n_qubits)

    print("All Optuna studies completed.")
