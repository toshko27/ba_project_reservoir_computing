"""Run Bonn top-configuration tests for one paradigm at a time."""

import argparse
import shlex
import sys
from pathlib import Path

from bioqrc import sweeps
from bioqrc.selection import READOUT_CHOICES as READOUTS
from ..paths import SCRIPT_DIR, STUDY_DIR

DEFAULT_READOUTS = ("linear", "rf", "svm_unscaled")
DEFAULT_TOP_CONFIGS = {
    "quantum": "quantum_reservoir_bonn_top_configs_f1.csv",
    "classical": "classical_reservoir_bonn_top_configs_f1.csv",
}
TESTS = {
    "quantum": ("quantum_testing_topconfigs.py", "--n_qubits", (2, 3, 4, 5)),
    "classical": ("classical_testing_topconfigs.py", "--nodes", (100, 300, 500)),
    "readout": ("readout_layer_testing_topconfigs_bonn.py", None, (None,)),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigm", choices=TESTS, help="Test type to run.")
    parser.add_argument(
        "--readouts",
        nargs="+",
        choices=READOUTS,
        default=DEFAULT_READOUTS,
        help="Readouts to request (default: linear, rf, svm_unscaled).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Legacy seed for the split and randomized PCA (default: 42).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Train/test split seed; defaults to --seed.",
    )
    parser.add_argument(
        "--seed-sweep",
        action="store_true",
        help="Run reservoir seeds 42 through 61, keeping split/PCA/readout seeds fixed.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of concurrent tests (default: 1).",
    )
    parser.add_argument(
        "--top-config-csv",
        help="CSV filename in studies/, or an explicit path; defaults to the F1 CSV.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_command(
    paradigm,
    readout,
    size,
    seed,
    top_config_csv,
    split_seed=None,
    reservoir_seed=None,
):
    script, size_flag, _ = TESTS[paradigm]
    command = [sys.executable, str(SCRIPT_DIR / script), "--readout", readout]
    if size_flag is not None:
        command.extend((size_flag, str(size)))
    command.extend(("--seed", str(seed)))
    if split_seed is not None:
        command.extend(("--split-seed", str(split_seed)))
    if reservoir_seed is not None:
        command.extend(("--reservoir-seed", str(reservoir_seed)))
    if top_config_csv is not None:
        command.extend(("--top-config-csv", top_config_csv))
    return command


def load_sweep_state(paradigm, top_config_csv):
    path = Path(top_config_csv or DEFAULT_TOP_CONFIGS[paradigm])
    if path.parent == Path("."):
        path = STUDY_DIR / path
    return sweeps.load_sweep_state(paradigm, path, STUDY_DIR)


def selected_top_config(top_configs, readout, size):
    return sweeps.selected_top_config(top_configs, readout, size)


def already_tested(config_row, completed, size_field, reservoir_seed, paradigm):
    fixed_seeds = {"split_seed": "42", "readout_seed": "42"}
    if paradigm == "classical":
        fixed_seeds["pca_seed"] = "42"
    return sweeps.matching_result(
        {**config_row, **fixed_seeds}, completed, size_field, reservoir_seed
    )


def main():
    args = parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1.")
    if args.seed_sweep and args.paradigm == "readout":
        raise SystemExit("The readout-only model has no reservoir seed to sweep.")
    if args.seed_sweep and (args.seed != 42 or args.split_seed not in (None, 42)):
        raise SystemExit(
            "The reservoir seed sweep fixes the split and PCA seed at 42. "
            "Use the single-run options to test another split."
        )
    _, _, sizes = TESTS[args.paradigm]
    top_config_csv = args.top_config_csv
    if top_config_csv is not None:
        path = Path(top_config_csv).expanduser()
        if path.parent != Path("."):
            top_config_csv = str(path.resolve())
    state = None
    if args.seed_sweep:
        state = load_sweep_state(args.paradigm, top_config_csv)
    runs, skipped = sweeps.pending_runs(
        args.readouts, sizes, args.paradigm, state, already_tested, None
    )
    commands = []
    for readout, size, reservoir_seed in runs:
        command = build_command(
            args.paradigm,
            readout,
            size,
            args.seed,
            top_config_csv,
            split_seed=42 if args.seed_sweep else args.split_seed,
            reservoir_seed=reservoir_seed,
        )
        print(shlex.join(command), flush=True)
        commands.append(command)

    if args.seed_sweep:
        print(f"Skipped {skipped} completed seed runs.", flush=True)

    if not args.dry_run:
        sweeps.run_commands(commands, args.jobs, SCRIPT_DIR)
    print("Dry run complete." if args.dry_run else "All top-config tests completed.")


if __name__ == "__main__":
    main()
