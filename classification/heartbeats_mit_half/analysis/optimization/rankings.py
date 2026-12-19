"""Read-only validation tables for the three MIT F1 notebooks."""

from statistics import fmean

import pandas as pd
from mit.optimization.extract import CLASSICAL_PARAMS, READOUT_COLUMNS
from mit.optimization.runner import STUDIES
from mit.optimization.trials import completed_trials
from mit.paths import STUDY_DIR


def ranked_trials(model, study_dir=STUDY_DIR):
    """Rank completed trials, including partial runs, without opening Optuna for writing."""
    _, name = STUDIES[model]
    rows = []
    for path in sorted((study_dir / name).glob(f"{name}_*.sqlite3")):
        for number, value, params, attrs in completed_trials(path, name):
            row = {
                "readout": attrs["readout"],
                "trial_number": number,
                "val_accuracy": fmean(attrs["val_accuracy_folds"]),
                "val_f1": value,
                "val_precision": attrs["mean_val_precision"],
                "val_recall": fmean(attrs["val_recall_folds"]),
            }
            if model == "classical":
                row["nodes"] = int(path.stem.rsplit("_nodes_", 1)[1])
                row.update({key: params[key] for key in CLASSICAL_PARAMS})
            elif model == "quantum":
                row.update(n_qubits=attrs["n_qubits"], tau=params["tau"])
            row.update({key: params.get(key) for key in READOUT_COLUMNS})
            rows.append(row)

    if not rows:
        raise ValueError(f"No completed trials in {study_dir / name}")
    frame = pd.DataFrame(rows)
    for column in (
        "nodes",
        "n_qubits",
        "tau",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
    ):
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    frame = frame.sort_values(["val_f1", "val_accuracy"], ascending=False)
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="rank")
    return frame
