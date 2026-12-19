"""Run ECG200 Optuna studies for one paradigm at a time."""

import argparse
import shlex
import subprocess
from pathlib import Path

from bioqrc import studies
from bioqrc.selection import READOUT_CHOICES as READOUTS
from ecg200_pipeline.paths import EXPERIMENT_DIR as SCRIPT_DIR, STUDIES_DIR

STUDIES = {
    "quantum": (
        "quantum_optuna_cv_study_ecg200.py",
        "quantum_ecg200_f1_balanced",
        "--n-qubits",
        (2, 3, 4, 5),
    ),
    "classical": (
        "classical_optuna_cv_study_ecg200.py",
        "classical_ecg200_f1_balanced",
        "--nodes",
        (100, 300, 500),
    ),
    "readout": (
        "readout_layer_optuna_cv_study_ecg200.py",
        "readout_layer_ecg200_f1_balanced",
        None,
        (None,),
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigm", choices=STUDIES)
    parser.add_argument("--readouts", nargs="+", choices=READOUTS, default=READOUTS)
    parser.add_argument(
        "--sizes", nargs="+", type=int, help="Subset of the paradigm's sizes"
    )
    parser.add_argument("--target-complete-trials", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=STUDIES_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    allowed = STUDIES[args.paradigm][3]
    if args.sizes is not None and any(size not in allowed for size in args.sizes):
        parser.error(f"--sizes must be selected from {allowed}")
    if args.target_complete_trials < 1:
        parser.error("--target-complete-trials must be positive")
    return args


def completed_trials(db_path: Path, study_name: str, paradigm: str, size):
    return studies.count_completed_trials(db_path, study_name, paradigm, size)


def main():
    args = parse_args()
    script, study_name, size_flag, default_sizes = STUDIES[args.paradigm]
    sizes = args.sizes if args.sizes is not None else default_sizes
    for readout in args.readouts:
        for size in sizes:
            nodes = size if args.paradigm == "classical" else None
            filename = studies.study_db_filename(study_name, readout, nodes)
            db_path = args.output_root / study_name / filename
            count = completed_trials(db_path, study_name, args.paradigm, size)
            label = f"{args.paradigm} {readout}" + (f" size={size}" if size else "")
            print(
                f"{label}: {count}/{args.target_complete_trials} complete", flush=True
            )
            while count < args.target_complete_trials:
                command = studies.resume_command(
                    SCRIPT_DIR / script,
                    readout,
                    args.target_complete_trials - count,
                    size_flag,
                    size,
                    extra_args=(
                        "--seed",
                        str(args.seed),
                        "--output-root",
                        str(args.output_root.resolve()),
                    ),
                )
                print(shlex.join(command), flush=True)
                if args.dry_run:
                    break
                subprocess.run(command, cwd=SCRIPT_DIR, check=True)
                updated = completed_trials(db_path, study_name, args.paradigm, size)
                if updated <= count:
                    raise RuntimeError(f"No new completed trials for {label}")
                count = updated
    print("Dry run complete." if args.dry_run else "All ECG200 studies completed.")


if __name__ == "__main__":
    main()
