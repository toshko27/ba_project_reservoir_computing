"""Run ECG200 F1 top-config tests for one paradigm at a time."""

import argparse
import shlex
import sys
from pathlib import Path

from bioqrc import sweeps
from bioqrc.selection import READOUT_CHOICES as READOUTS
from ecg200_pipeline.paths import EXPERIMENT_DIR as SCRIPT_DIR, STUDIES_DIR

DEFAULT_READOUTS = ("linear", "rf", "svm_unscaled")
DEFAULT_TOP_CONFIGS = {
    "quantum": "quantum_reservoir_ecg200_top_configs_f1.csv",
    "classical": "classical_reservoir_ecg200_top_configs_f1.csv",
}
TESTS = {
    "quantum": ("quantum_testing_topconfigs_f1_ecg200.py", "--n-qubits", (2, 3, 4, 5)),
    "classical": (
        "classical_testing_topconfigs_f1_ecg200.py",
        "--nodes",
        (100, 300, 500),
    ),
    "readout": ("readout_layer_testing_topconfigs_ecg200.py", None, (None,)),
}


def load_sweep_state(paradigm, top_config_csv, output_root):
    path = Path(top_config_csv or DEFAULT_TOP_CONFIGS[paradigm])
    if path.parent == Path("."):
        path = STUDIES_DIR / path
    return sweeps.load_sweep_state(paradigm, path, output_root)


def selected_top_config(top_configs, requested, size):
    return sweeps.selected_top_config(top_configs, requested, size)


def already_tested(config_row, completed, size_field, seed, paradigm):
    required = {"test_name": f"test_{paradigm}", "readout_seed": "42"}
    return sweeps.matching_result(config_row, completed, size_field, seed, required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigm", choices=TESTS)
    parser.add_argument(
        "--readouts", nargs="+", choices=READOUTS, default=DEFAULT_READOUTS
    )
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed-sweep",
        action="store_true",
        help="Run reservoir seeds 42 through 61 and skip completed configurations.",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--top-config-csv")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to studies/ for sweeps and studies/testing_results/ otherwise.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.jobs > 1 and not args.seed_sweep:
        parser.error("--jobs above 1 requires --seed-sweep")
    if args.seed_sweep and args.paradigm == "readout":
        parser.error("the readout-only model has no reservoir seed to sweep")
    if args.seed_sweep and args.seed != 42:
        parser.error("--seed-sweep uses reservoir seeds 42 through 61")

    script, size_flag, default_sizes = TESTS[args.paradigm]
    sizes = args.sizes if args.sizes is not None else default_sizes
    if any(size not in default_sizes for size in sizes):
        parser.error(f"--sizes must be selected from {default_sizes}")
    csv_path = args.top_config_csv
    if csv_path is not None:
        path = Path(csv_path).expanduser()
        if path.parent != Path("."):
            csv_path = str(path.resolve())
    output_root = (
        args.output_root
        or (STUDIES_DIR if args.seed_sweep else STUDIES_DIR / "testing_results")
    ).resolve()
    state = None
    if args.seed_sweep:
        state = load_sweep_state(args.paradigm, csv_path, output_root)
    runs, skipped = sweeps.pending_runs(
        args.readouts, sizes, args.paradigm, state, already_tested, args.seed
    )
    commands = []
    for readout, size, reservoir_seed in runs:
        command = [
            sys.executable,
            str(SCRIPT_DIR / script),
            "--readout",
            readout,
        ]
        if size_flag is not None:
            command.extend((size_flag, str(size)))
        command.extend(
            (
                "--seed",
                str(reservoir_seed),
                "--output-root",
                str(output_root),
            )
        )
        if args.seed_sweep:
            command.append("--seed-sweep")
        if csv_path is not None:
            command.extend(("--top-config-csv", csv_path))
        print(shlex.join(command), flush=True)
        commands.append(command)

    if args.seed_sweep:
        print(f"Skipped {skipped} completed seed runs.", flush=True)

    if not args.dry_run:
        sweeps.run_commands(commands, args.jobs, SCRIPT_DIR)
    print("Dry run complete." if args.dry_run else "All ECG200 tests completed.")


if __name__ == "__main__":
    main()
