import argparse
import csv
import sys
from pathlib import Path

from typing_extensions import TypeAlias

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mit.paths import STUDY_DIR

EXPORT_DIR = Path(__file__).resolve().parent / "exports"

ConfigRow: TypeAlias = dict[str, str]
ConfigKey: TypeAlias = tuple[str, int]


def score(row):
    return float(row["mean_val_f1"]), -int(row["trial_number"])


def filtered_row(row, paradigm: str):
    readout = row["readout"]

    if paradigm == "classical":
        specific_parameters = {
            "nodes": row["nodes"],
            "input_scaling": row["input_scaling"],
            "bias_scaling": row["bias_scaling"],
            "spectral_radius": row["spectral_radius"],
        }
    elif paradigm == "quantum":
        specific_parameters = {
            "n_qubits": row["n_qubits"],
            "tau": row["tau"],
        }
    elif paradigm == "final":
        specific_parameters = {}
    else:
        raise ValueError(
            "Invalid paradigm. Only supported paradigms are classical/quantum",
            f"You provided {paradigm}",
        )

    result = {
        "readout": readout,
        **specific_parameters,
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Extracting tool for top configs for optuna studies")
    )
    parser.add_argument("--paradigm", type=str, default="classical")
    return parser.parse_args()


def main():
    args = parse_args()
    INPUT_CSV = STUDY_DIR / "final_layer_mit_all_trials.csv"
    OUTPUT_CSV = EXPORT_DIR / "final_layer_mit_top_configs_f1.csv"
    if args.paradigm in ["quantum", "classical"]:
        INPUT_CSV = STUDY_DIR / f"{args.paradigm}_reservoir_mit_all_trials.csv"
        OUTPUT_CSV = (
            EXPORT_DIR / f"{args.paradigm}_reservoir_mit_top_configs_f1_score.csv"
        )
    best_by_group: dict[ConfigKey, ConfigRow] = {}

    if OUTPUT_CSV.exists():
        raise FileExistsError(f"Output file already exists: {OUTPUT_CSV}")

    source = EXPORT_DIR / INPUT_CSV.name
    if not source.is_file():
        source = INPUT_CSV
    print(f"Reading historical trials from {source}")
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = row["readout"]
            if args.paradigm == "classical":
                key = (row["readout"], int(row["nodes"]))
            if args.paradigm == "quantum":
                key = (row["readout"], int(row["n_qubits"]))
            current = best_by_group.get(key)
            if current is None or score(row) > score(current):
                best_by_group[key] = row

    top_configs = [
        filtered_row(best_by_group[key], paradigm=args.paradigm)
        for key in sorted(best_by_group, key=lambda item: (item[0], item[1]))
    ]
    if args.paradigm == "classical":
        specific_parameters = [
            "nodes",
            "input_scaling",
            "bias_scaling",
            "spectral_radius",
        ]
    else:
        specific_parameters = [
            "n_qubits",
            "tau",
        ]

    fieldnames = [
        "readout",
        *specific_parameters,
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
