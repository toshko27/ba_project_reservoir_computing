"""Test F1-selected MIT half configurations, optionally sweeping reservoir seeds."""

import argparse
import os
import shlex
import subprocess
import sys

from functools import partial

import mit.testing.common as sweep
from bioqrc.sweeps import DEFAULT_SEEDS, parallel_results, plan_seed_runs

TEST_SCRIPTS = {
    "classical": "classical_testing_topconfigs_mit.py",
    "quantum": "quantum_testing_topconfigs_mit.py",
    "readout": "readout_layer_testing_topconfigs_mit.py",
}


def parse_args(legacy_sweep):
    parser = argparse.ArgumentParser(description=__doc__)
    if legacy_sweep:
        parser.add_argument("--model", choices=("both", *sweep.MODELS), default="both")
        parser.set_defaults(seed_sweep=True, seed=42)
    else:
        parser.add_argument("model", choices=TEST_SCRIPTS)
        parser.add_argument("--seed-sweep", action="store_true")
        parser.add_argument("--seed", type=int, default=42, help="Single-run seed")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent evaluations")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Reservoir seeds (default: 42 through 61)",
    )
    parser.add_argument(
        "--readouts",
        nargs="+",
        choices=tuple(
            dict.fromkeys(
                name
                for family, variants in sweep.READOUT_FAMILIES.items()
                for name in (family, *variants)
            )
        ),
        default=tuple(sweep.READOUT_FAMILIES),
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        help="Node or qubit counts for a single --model",
    )
    parser.add_argument(
        "--maxsize",
        type=int,
        default=sweep.DEFAULT_MAXSIZE,
        help="Maximum examples per class in each split (default: %(default)s)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print pending commands")
    args = parser.parse_args()
    if args.jobs < 1 or args.maxsize < 1:
        parser.error("--jobs and --maxsize must be positive")
    if args.seed_sweep and args.model == "readout":
        parser.error("the readout model has no reservoir seed")
    if args.seed_sweep and args.seed != 42:
        parser.error("--seed-sweep fixes the PCA and random forest seeds at 42")
    if args.seeds and not args.seed_sweep:
        parser.error("--seeds requires --seed-sweep")
    args.seeds = args.seeds or DEFAULT_SEEDS
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("--seeds entries must be unsigned 32-bit integers")
    if args.sizes:
        if args.model not in sweep.MODELS:
            parser.error("--sizes requires --model classical or --model quantum")
        if not set(args.sizes).issubset(sweep.MODELS[args.model][1]):
            parser.error(
                f"supported sizes for {args.model}: {sweep.MODELS[args.model][1]}"
            )
    args.readouts = tuple(
        dict.fromkeys(
            name if name in sweep.READOUT_FAMILIES else sweep.readout_family(name)
            for name in args.readouts
        )
    )
    return args


def evaluation_command(model, size_field, size, readout, maxsize):
    script = sweep.SCRIPT_DIR / TEST_SCRIPTS[model]
    command = [
        sys.executable,
        "-u",
        str(script),
        "--readout",
        readout,
        "--maxsize",
        str(maxsize),
    ]
    if size_field is not None:
        command.extend((f"--{size_field}", str(size)))
    return command


def f1_commands(args):
    model = args.model
    size_field, sizes = sweep.MODELS.get(model, (None, (None,)))
    configs = sweep.load_top_configs(model)
    commands = []
    for family in args.readouts:
        for size in dict.fromkeys(args.sizes or sizes):
            config = sweep.select_top_config(configs, family, size)
            command = evaluation_command(
                model, size_field, size, config["readout"], args.maxsize
            )
            commands.append([*command, "--f1", "--seed", str(args.seed)])
    return commands


def pending_commands(args, model, *, normal=False):
    size_field, sizes = sweep.MODELS[model]
    configs = sweep.load_top_configs(model)
    path = sweep.result_path(model, normal=normal)
    previous = {
        (
            row["readout_family"],
            row[size_field],
            row["maxsize"],
            row["reservoir_seed"],
        ): row
        for row in (sweep.read_csv(path) if path.exists() else [])
    }

    def completed_seed(config, seed):
        identity = sweep.run_identity(model, config, args.maxsize, seed, normal=normal)
        key = (
            identity["readout_family"],
            identity[size_field],
            identity["maxsize"],
            identity["reservoir_seed"],
        )
        return key in previous and sweep.completed_run(model, previous[key], identity)

    selections = []
    for family in args.readouts:
        for size in dict.fromkeys(args.sizes or sizes):
            config = sweep.select_top_config(configs, family, size)
            selections.append((config["readout"], size, config))
    runs, skipped = plan_seed_runs(
        selections, dict.fromkeys(args.seeds), completed_seed
    )
    commands = []
    for readout, size, seed in runs:
        command = evaluation_command(model, size_field, size, readout, args.maxsize)
        if normal:
            command.append("--normal-split")
        commands.append([*command, "--reservoir-seed", str(seed)])
    print(f"{model}: {len(commands)} pending, {skipped} completed", flush=True)
    return commands


def evaluate(command, env):
    print(f"Starting {shlex.join(command)}", flush=True)
    return subprocess.run(
        command,
        cwd=sweep.SCRIPT_DIR,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def main(*, legacy_sweep=False, normal=False):
    args = parse_args(legacy_sweep)
    if normal and not args.seed_sweep:
        raise SystemExit("Use --seed-sweep for the MIT normal split.")
    if args.seed_sweep:
        models = sweep.MODELS if args.model == "both" else (args.model,)
        commands = [
            command
            for model in models
            for command in pending_commands(args, model, normal=normal)
        ]
    else:
        commands = f1_commands(args)
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return 0
    if not commands:
        return 0

    env = {**os.environ, "MPLBACKEND": "Agg"}
    failures = 0
    results = parallel_results(commands, args.jobs, partial(evaluate, env=env))
    for count, (command, result) in enumerate(results, start=1):
        status = (
            "completed" if result.returncode == 0 else f"failed ({result.returncode})"
        )
        print(
            f"[{count}/{len(commands)}] {status} {shlex.join(command)}\n"
            f"{result.stdout.rstrip()}",
            flush=True,
        )
        failures += result.returncode != 0
    print(f"{len(commands) - failures} completed, {failures} failed.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
