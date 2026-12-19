"""Resume the MIT half F1 studies to a target number of completed trials."""

import argparse
import shlex
import subprocess

from bioqrc import studies
from mit.paths import SCRIPT_DIR, STUDY_DIR, study_db_filename

READOUTS = ("linear_unscaled", "linear", "rf", "svm_scaled", "svm_unscaled")
STUDIES = {
    "classical": (
        "classical_optuna_cv_study_mit.py",
        "classical_mit_half_f1_multiclass_weighted",
    ),
    "quantum": (
        "quantum_optuna_cv_study_mit.py",
        "quantum_mit_half_f1_multiclass_weighted",
    ),
    "readout": (
        "readout_layer_optuna_cv_study_mit.py",
        "final_layer_mit_f1_multiclass_weighted",
    ),
}
SIZES = {
    "classical": ("--nodes", (100, 300, 500)),
    "quantum": ("--n-qubits", (2, 3, 4, 5)),
    "readout": (None, (None,)),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=STUDIES)
    parser.add_argument("--readouts", nargs="+", choices=READOUTS, default=READOUTS)
    parser.add_argument("--target-complete-trials", "--n-trials", type=int, default=75)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.target_complete_trials < 1:
        parser.error("--target-complete-trials must be positive")
    return args


def completed_trials(model, study_name, readout, size):
    nodes = size if model == "classical" else None
    path = STUDY_DIR / study_name / study_db_filename(study_name, readout, nodes)
    return studies.count_completed_trials(path, study_name, model, size)


def main():
    args = parse_args()
    script, study_name = STUDIES[args.model]
    flag, sizes = SIZES[args.model]
    for readout in dict.fromkeys(args.readouts):
        for size in sizes:
            complete = completed_trials(args.model, study_name, readout, size)
            label = readout if size is None else f"{readout} {flag} {size}"
            remaining = args.target_complete_trials - complete
            if remaining <= 0:
                print(f"{label}: {complete} completed, target reached", flush=True)
                continue
            command = studies.resume_command(
                SCRIPT_DIR / script, readout, remaining, flag, size
            )
            print(f"{label}: {complete} completed, scheduling {remaining}", flush=True)
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=SCRIPT_DIR, check=True)


if __name__ == "__main__":
    main()
