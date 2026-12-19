"""Run the Bonn quantum, classical, or final-layer Optuna studies."""

import argparse
import shlex
import subprocess

from bioqrc import studies
from ..paths import SCRIPT_DIR, STUDY_DIR


READOUTS = [
    "linear_unscaled",
    "linear",
    "rf",
    "svm_scaled",
    "svm_unscaled",
]

STUDIES = {
    "quantum": {
        "script": "quantum_optuna_cv_study_bonn.py",
        "study_name": "quantum_seizure_bonn_f1_weighted",
        "size_flag": "--n-qubits",
        "sizes": [2, 3, 4, 5],
    },
    "classical": {
        "script": "classical_optuna_cv_study_bonn.py",
        "study_name": "classical_seizure_bonn_f1_weighted",
        "size_flag": "--nodes",
        "sizes": [100, 300, 500],
    },
    "readout": {
        "script": "readout_layer_optuna_cv_study_bonn.py",
        "study_name": "final_layer_seizure_bonn_f1_weighted",
        "size_flag": None,
        "sizes": [None],
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paradigm",
        choices=STUDIES,
        help="Study type to run.",
    )
    parser.add_argument(
        "--readouts",
        nargs="+",
        choices=READOUTS,
        default=READOUTS,
        help="Readouts to run (default: all).",
    )
    parser.add_argument(
        "--target-complete-trials",
        "--n-trials",
        type=int,
        default=75,
        help="Target completed trials per readout and size (default: 75).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running them.",
    )
    args = parser.parse_args()
    if args.target_complete_trials < 1:
        parser.error("--target-complete-trials must be at least 1")
    return args


def completed_trials(paradigm, study, readout, size):
    study_name = study["study_name"]
    nodes = size if paradigm == "classical" else None
    filename = studies.study_db_filename(study_name, readout, nodes)
    db_path = STUDY_DIR / study_name / filename
    return studies.count_completed_trials(db_path, study_name, paradigm, size)


def build_command(study, readout, size, n_trials):
    return studies.resume_command(
        SCRIPT_DIR / study["script"], readout, n_trials, study["size_flag"], size
    )


def main():
    args = parse_args()
    study = STUDIES[args.paradigm]

    for readout in args.readouts:
        for size in study["sizes"]:
            label = f"{args.paradigm}: {readout}"
            if size is not None:
                label += f", size={size}"

            complete = completed_trials(args.paradigm, study, readout, size)
            target = args.target_complete_trials
            print(f"{label}: {complete}/{target} completed", flush=True)
            while complete < target:
                command = build_command(study, readout, size, target - complete)
                print(f"  {shlex.join(command)}", flush=True)
                if args.dry_run:
                    break
                subprocess.run(command, cwd=SCRIPT_DIR, check=True)
                updated = completed_trials(args.paradigm, study, readout, size)
                if updated <= complete:
                    raise RuntimeError(f"No new completed trials for {label}")
                complete = updated

    if args.dry_run:
        print("Dry run complete; no studies were started.")
    else:
        print("All Optuna studies completed.")


if __name__ == "__main__":
    main()
