"""Export the best completed validation-F1 trial per ECG200 readout and size."""

import argparse
from pathlib import Path

from bioqrc import extraction

from ecg200_pipeline.paths import STUDIES_DIR

STUDIES = {
    "quantum": (
        "quantum_ecg200_f1_balanced",
        "quantum_reservoir_ecg200_top_configs_f1.csv",
        ("n_qubits", "tau"),
    ),
    "classical": (
        "classical_ecg200_f1_balanced",
        "classical_reservoir_ecg200_top_configs_f1.csv",
        ("nodes", *extraction.CLASSICAL_PARAMS),
    ),
    "readout": (
        "readout_layer_ecg200_f1_balanced",
        "readout_layer_ecg200_top_configs_f1.csv",
        (),
    ),
}


def validation_metrics(attrs):
    return {
        "val_accuracy": attrs["mean_val_accuracy"],
        "val_recall": attrs["mean_val_recall"],
        "mean_val_f1": attrs["mean_val_f1"],
        "mean_val_precision": attrs["mean_val_precision"],
    }


def best_configs(paradigm: str, studies_dir: Path = STUDIES_DIR):
    name = STUDIES[paradigm][0]
    return extraction.best_configs(
        studies_dir / name, name, paradigm, validation_metrics
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigm", choices=(*STUDIES, "all"), nargs="?", default="all")
    parser.add_argument("--studies-dir", type=Path, default=STUDIES_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--overwrite", action="store_true", help="Refresh existing F1 CSV files"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Compare saved CSVs without writing"
    )
    args = parser.parse_args()
    models = STUDIES if args.paradigm == "all" else (args.paradigm,)
    extraction.export_configs(
        args.studies_dir,
        STUDIES,
        models,
        validation_metrics,
        overwrite=args.overwrite,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
