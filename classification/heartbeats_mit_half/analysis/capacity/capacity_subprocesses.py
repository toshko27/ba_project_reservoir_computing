import argparse
import subprocess
import sys
from pathlib import Path


def run_capacity_study(readout_name: str, reservoir_name: str):
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("capacity_plots_mit.py")),
        "--readout",
        readout_name,
        "--reservoir",
        reservoir_name,
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Run historical capacity plots across readouts and reservoirs."
    ).parse_args()
    readout_methods = ["linear", "linear_unscaled", "svm_scaled", "svm_unscaled", "rf"]
    reservoirs = ["quantum", "classical"]
    for readout in readout_methods:
        for reservoir in reservoirs:
            if reservoir == "quantum" and readout == "linear_unscaled":
                print(
                    f"\nSkipping capacity study for readout: {readout} and reservoir: {reservoir} (not applicable)"
                )
                continue
            print(
                f"\nRunning capacity study for readout: {readout} and reservoir: {reservoir}"
            )
            run_capacity_study(readout, reservoir)

    print("All capacity studies completed.")
