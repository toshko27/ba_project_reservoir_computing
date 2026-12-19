"""Rebuild MIT half F1 configurations from the single-objective SQLite studies."""

import argparse
import math
import sqlite3
from pathlib import Path
from statistics import fmean

from bioqrc.extraction import CLASSICAL_PARAMS, csv_bytes, keep_best_f1
from bioqrc.selection import READOUT_COLUMNS
from mit.optimization.runner import READOUTS, SIZES, STUDIES
from mit.optimization.trials import completed_trials
from mit.paths import STUDY_DIR, study_db_filename
from mit.testing.common import (
    F1_CONFIG_STEMS,
    READOUT_KEYS,
    readout_family,
)


def config_row(model, readout, size, params, attrs):
    """Match the historical CSV exactly. Sweep identities include the raw strings."""
    row = {"readout": readout}
    if model == "classical":
        row["nodes"] = str(size)
        for key in CLASSICAL_PARAMS:
            row[key] = format(params[key], ".15g")
    elif model == "quantum":
        row["n_qubits"] = str(size)
        row["tau"] = format(params["tau"], ".15g")

    row.update(dict.fromkeys(READOUT_COLUMNS, ""))
    for key in READOUT_KEYS[readout_family(readout)]:
        row[key] = format(params[key], ".15g")

    row["val_accuracy"] = str(fmean(attrs["val_accuracy_folds"]))
    row["val_recall"] = str(fmean(attrs["val_recall_folds"]))
    row["mean_val_f1"] = str(attrs["mean_val_f1"])
    row["mean_val_precision"] = str(attrs["mean_val_precision"])
    for key, value in row.items():
        if key == "readout" or (key in READOUT_COLUMNS and value == ""):
            continue
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite value for {key}")
    return row


def extract_model(model, study_dir, *, all_trials=None):
    """Select one winner per readout variant and size, keeping provenance separate."""
    _, study_name = STUDIES[model]
    _, sizes = SIZES[model]
    winners = {}
    # Quantum trials for all sizes share the same database.
    node_counts = sizes if model == "classical" else (None,)
    for readout in sorted(READOUTS):
        for nodes in node_counts:
            filename = study_db_filename(study_name, readout, nodes)
            path = study_dir / study_name / filename
            for number, value, params, attrs in completed_trials(path, study_name):
                try:
                    if (
                        attrs["readout"] != readout
                        or attrs.get("nodes", nodes) != nodes
                    ):
                        raise ValueError(
                            "Readout or node count disagrees with database"
                        )
                    size = attrs["n_qubits"] if model == "quantum" else nodes
                    if size not in sizes or (
                        size is not None and not isinstance(size, int)
                    ):
                        raise ValueError(f"Unexpected reservoir size {size!r}")
                    if attrs["mean_val_f1"] != value:
                        raise ValueError("Objective differs from mean_val_f1")
                    row = config_row(model, readout, size, params, attrs)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}, trial {number}: {error}") from error

                source = {
                    "database": str(path.relative_to(study_dir)),
                    "study_name": study_name,
                    "trial_number": number,
                    "readout": readout,
                }
                if model == "classical":
                    source["nodes"] = size
                elif model == "quantum":
                    source["n_qubits"] = size
                    source["n_qubits_source"] = attrs.get(
                        "n_qubits_source", "trial attribute"
                    )
                if all_trials is not None:
                    all_trials.append({**source, **row})

                keep_best_f1(winners, row, number, size, source)

    expected = {(readout, size) for readout in READOUTS for size in sizes}
    missing = expected.difference(winners)
    if missing:
        raise ValueError(f"{study_name}: no completed trials for {sorted(missing)}")
    selected = [winners[key] for key in sorted(winners)]
    return [row for _, row, _ in selected], [source for _, _, source in selected]


def export(models, study_dir, output_dir, *, verify=False, include_trials=False):
    """Check all requested files before publishing any missing outputs."""
    outputs = {}
    for model in models:
        trials = [] if include_trials else None
        rows, sources = extract_model(model, study_dir, all_trials=trials)
        stem = F1_CONFIG_STEMS[model]
        outputs[output_dir / f"{stem}.csv"] = rows
        provenance = output_dir / f"{stem}_sources.csv"
        # Baselines created before this extractor have no provenance file.
        if not verify or provenance.exists():
            outputs[provenance] = sources
        if include_trials:
            outputs[output_dir / f"{stem}_trials.csv"] = trials

    pending = {}
    for path, rows in outputs.items():
        content = csv_bytes(rows)
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(
                    f"{path} differs from SQLite. Export to a fresh --output-dir for comparison."
                )
            print(f"Verified {len(rows)} rows in {path}")
        elif verify:
            raise FileNotFoundError(f"Missing CSV: {path}")
        else:
            pending[path] = content

    for path, content in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
        print(f"Saved {len(outputs[path])} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*STUDIES, "all"))
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=STUDY_DIR,
        help="Root containing study subdirectories.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="CSV directory (defaults to --study-dir)."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare existing configurations and any source CSVs without writing.",
    )
    parser.add_argument(
        "--include-trials",
        action="store_true",
        help="Also export or check one row per completed trial.",
    )
    args = parser.parse_args()
    models = STUDIES if args.model == "all" else (args.model,)
    try:
        export(
            models,
            args.study_dir,
            args.output_dir or args.study_dir,
            verify=args.verify,
            include_trials=args.include_trials,
        )
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
