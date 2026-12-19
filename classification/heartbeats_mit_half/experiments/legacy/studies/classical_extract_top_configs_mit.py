import csv
import sys
from pathlib import Path

from typing_extensions import TypeAlias

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mit.paths import STUDY_DIR

EXPORT_DIR = Path(__file__).resolve().parent / "exports"

ConfigRow: TypeAlias = dict[str, str]
ConfigKey: TypeAlias = tuple[str, int]

INPUT_CSV = STUDY_DIR / "classical_reservoir_mit_all_trials.csv"
OUTPUT_CSV = EXPORT_DIR / "classical_reservoir_mit_top_configs.csv"


def score(row):
    return float(row["val_accuracy"]), -int(row["trial_number"])


def filtered_row(row):
    readout = row["readout"]
    result = {
        "readout": readout,
        "nodes": row["nodes"],
        "input_scaling": row["input_scaling"],
        "bias_scaling": row["bias_scaling"],
        "spectral_radius": row["spectral_radius"],
        "beta": "",
        "C": "",
        "n_estimators": "",
        "max_depth": "",
        "min_samples_leaf": "",
        "val_accuracy": row["val_accuracy"],
        "val_recall": row["val_recall"],
        "mean_val_f1": row["mean_val_f1"],
        "mean_val_precision": row["mean_val_precision"],
    }

    if readout in {"linear", "linear_unscaled"}:
        result["beta"] = row["beta"]
    elif readout in {"svm", "svm_scaled", "svm_unscaled"}:
        result["C"] = row["C"]
    elif readout == "rf":
        result["n_estimators"] = row["n_estimators"]
        result["max_depth"] = row["max_depth"]
        result["min_samples_leaf"] = row["min_samples_leaf"]

    return result


def main():
    best_by_group: dict[ConfigKey, ConfigRow] = {}
    source = EXPORT_DIR / INPUT_CSV.name
    if not source.is_file():
        source = INPUT_CSV
    print(f"Reading historical trials from {source}")
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["readout"], int(row["nodes"]))
            current = best_by_group.get(key)
            if current is None or score(row) > score(current):
                best_by_group[key] = row

    top_configs = [
        filtered_row(best_by_group[key])
        for key in sorted(best_by_group, key=lambda item: (item[0], item[1]))
    ]

    fieldnames = [
        "readout",
        "nodes",
        "input_scaling",
        "bias_scaling",
        "spectral_radius",
        "beta",
        "C",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "val_accuracy",
        "val_recall",
        "mean_val_f1",
        "mean_val_precision",
    ]

    EXPORT_DIR.mkdir(exist_ok=True)
    with OUTPUT_CSV.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(top_configs)

    print(f"Saved {len(top_configs)} top configurations to {OUTPUT_CSV}")
    print("Done!")


if __name__ == "__main__":
    main()
