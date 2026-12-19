"""Plan and run reservoir seed sweeps without importing model dependencies."""

import csv
import shlex
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from bioqrc.selection import choose_f1_readout

DEFAULT_SEEDS = range(42, 62)


def weighted_result_path(output_root, config_path):
    return output_root / f"{config_path.stem}_testing_results_weighted_seed_sweep.csv"


def load_sweep_state(paradigm, config_path, output_root):
    """Index the last scored row per variant, size and reservoir seed."""
    size_field = "nodes" if paradigm == "classical" else "n_qubits"
    with config_path.open(newline="") as handle:
        configs = {
            (row["readout"], row[size_field]): row for row in csv.DictReader(handle)
        }
    path = weighted_result_path(output_root, config_path)
    completed = {}
    if path.exists():
        with path.open(newline="") as handle:
            completed = {
                (row["readout"], row[size_field], row["reservoir_seed"]): row
                for row in csv.DictReader(handle)
                if row.get("test_f1")
            }
    return configs, completed, size_field


def selected_top_config(top_configs, requested, size):
    group = (str(size),)
    selected = choose_f1_readout(top_configs, requested, group)
    return top_configs[(selected, *group)]


def matching_result(config_row, completed, size_field, seed, *additional):
    """Check all required fields after looking up the selected variant."""
    key = (config_row["readout"], config_row[size_field], str(seed))
    row = completed.get(key)
    return row is not None and all(
        row.get(name) == value
        for fields in (config_row, *additional)
        for name, value in fields.items()
    )


def pending_runs(readouts, sizes, paradigm, state, already_tested, single_seed):
    """Plan Bonn and ECG200 jobs in CLI order. Single runs bypass resume checks."""
    if state is None:
        return [(r, size, single_seed) for r in readouts for size in sizes], 0
    configs, completed, size_field = state

    def completed_seed(config, seed):
        return already_tested(config, completed, size_field, seed, paradigm)

    selections = (
        (readout, size, selected_top_config(configs, readout, size))
        for readout in readouts
        for size in sizes
    )
    return plan_seed_runs(selections, DEFAULT_SEEDS, completed_seed)


def plan_seed_runs(selections, seeds, completed_seed):
    """Expand (CLI readout, size, config) selections in order, skipping saved runs."""
    runs = []
    skipped = 0
    for readout, size, config in selections:
        for seed in seeds:
            if completed_seed(config, seed):
                skipped += 1
            else:
                runs.append((readout, size, seed))
    return runs, skipped


def parallel_results(commands, jobs, worker):
    """Yield command results in completion order for runner-specific handling."""
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(worker, command): command for command in commands}
        for future in as_completed(futures):
            yield futures[future], future.result()


def run_commands(commands, jobs, cwd):
    """Stream serial output and show captured parallel output on failure."""
    if jobs == 1:
        for command in commands:
            subprocess.run(command, cwd=cwd, check=True)
        return
    worker = partial(
        subprocess.run,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for count, (command, result) in enumerate(
        parallel_results(commands, jobs, worker), 1
    ):
        if result.returncode:
            print(result.stdout, flush=True)
            result.check_returncode()
        print(f"Completed {count}/{len(commands)}: {shlex.join(command)}", flush=True)


def append_result(path: Path, row: dict, identity: dict | None = None):
    """Replace matching sweep rows under a lock, or append ordinary results."""
    import fcntl

    lock_path = path.with_name(f"{path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = []
        fields = list(row)
        if path.exists():
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                existing = list(reader)
                fields = list(reader.fieldnames or fields)
        if identity is not None:
            existing = [
                item
                for item in existing
                if any(item.get(key) != str(value) for key, value in identity.items())
            ]
        fields.extend(name for name in row if name not in fields)
        # Readers can safely resume from the previous complete CSV during a write.
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=path.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            try:
                writer = csv.DictWriter(
                    handle, fieldnames=fields, extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(existing)
                writer.writerow(row)
                handle.close()
                if path.exists():
                    shutil.copymode(path, temp_path)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
