import subprocess
import sys
from pathlib import Path

MIT_DIR = Path(__file__).resolve().parents[2]


def run_optuna_study(readout_name: str):
    command = [
        sys.executable,
        str(MIT_DIR / "readout_layer_optuna_cv_study_mit.py"),
        "--readout",
        readout_name,
        "--n-trials",
        "75",
        "--resume-existing-db",
    ]
    subprocess.run(command, cwd=MIT_DIR, check=True)


if __name__ == "__main__":
    readout_methods = ["rf", "svm_scaled", "svm_unscaled"]
    readout_methods = ["svm_scaled", "svm_unscaled"]
    for readout in readout_methods:
        print(f"Testing top configs for readout: {readout}")
        run_optuna_study(readout_name=readout)

    print("All Optuna studies completed.")
