"""Select F1 winners and serialize classification study results."""

import csv
import io
import re

from .selection import READOUT_COLUMNS
from .trials import completed_trials

CLASSICAL_PARAMS = ("input_scaling", "bias_scaling", "spectral_radius")
METRICS = ("val_accuracy", "val_recall", "mean_val_f1", "mean_val_precision")


def keep_best_f1(winners, row, number, size, source=None):
    """Prefer higher validation F1, then the earliest trial within each group."""
    key = (row["readout"], size)
    rank = (float(row["mean_val_f1"]), -number)
    if key not in winners or rank > winners[key][0]:
        winners[key] = (rank, row, source)


def best_configs(study_dir, study_name, model, metrics):
    """Select available groups from a directory of Optuna databases."""
    paths = sorted(study_dir.glob("*.sqlite3"))
    if not paths:
        raise FileNotFoundError(f"No Optuna databases found in {study_dir}")

    winners = {}
    for path in paths:
        nodes = re.search(r"_nodes_(\d+)\.sqlite3$", path.name)
        for number, _, params, attrs in completed_trials(
            path, study_name, decode_params=True
        ):
            row = {"readout": attrs["readout"]}
            size = None
            if model == "quantum":
                size = int(attrs["n_qubits"])
                row.update(n_qubits=size, tau=params["tau"])
            elif model == "classical":
                if nodes is None:
                    raise ValueError(f"Missing node count in {path.name}")
                size = int(nodes.group(1))
                row["nodes"] = size
                row.update({key: params[key] for key in CLASSICAL_PARAMS})
            row.update({key: params.get(key, "") for key in READOUT_COLUMNS})
            row.update(metrics(attrs))
            keep_best_f1(winners, row, number, size)
    return [winners[key][1] for key in sorted(winners)]


def csv_bytes(rows, fields=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def export_configs(
    studies_dir, studies, models, metrics, *, overwrite=False, verify=False
):
    """Validate all requested exports before writing any CSV."""
    pending = {}
    for model in models:
        name, filename, specific = studies[model]
        path = studies_dir / filename
        if path.exists() and not (overwrite or verify):
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
        rows = best_configs(studies_dir / name, name, model, metrics)
        fields = ("readout", *specific, *READOUT_COLUMNS, *METRICS)
        content = csv_bytes(rows, fields)
        if verify:
            if path.read_bytes() != content:
                raise ValueError(f"{path} differs from SQLite")
            print(f"Verified {len(rows)} configurations in {path}")
        else:
            pending[path] = (content, len(rows))

    for path, (content, count) in pending.items():
        with path.open("wb" if overwrite else "xb") as handle:
            handle.write(content)
        print(f"Saved {count} configurations to {path}")
