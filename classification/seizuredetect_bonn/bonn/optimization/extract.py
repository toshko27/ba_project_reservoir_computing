"""Export the best validation-F1 configuration from each Bonn study group."""

import argparse
from statistics import fmean

from bioqrc import extraction

from ..paths import STUDY_DIR as STUDIES_DIR

STUDIES = {
    "quantum": (
        "quantum_seizure_bonn_f1_weighted",
        "quantum_reservoir_bonn_top_configs_f1.csv",
        ("n_qubits", "tau"),
    ),
    "classical": (
        "classical_seizure_bonn_f1_weighted",
        "classical_reservoir_bonn_top_configs_f1.csv",
        ("nodes", *extraction.CLASSICAL_PARAMS),
    ),
    "final": (
        "final_layer_seizure_bonn_f1_weighted",
        "final_layer_bonn_top_configs_f1.csv",
        (),
    ),
}


def validation_metrics(attrs):
    """Older Bonn trials only stored fold scores for some metrics."""

    def mean(metric):
        value = attrs.get(f"mean_val_{metric}")
        return (
            float(value) if value is not None else fmean(attrs[f"val_{metric}_folds"])
        )

    return {
        "val_accuracy": mean("accuracy"),
        "val_recall": mean("recall"),
        "mean_val_f1": float(attrs["mean_val_f1"]),
        "mean_val_precision": mean("precision"),
    }


def top_configs(paradigm, study_folder):
    return extraction.best_configs(
        STUDIES_DIR / study_folder, study_folder, paradigm, validation_metrics
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--overwrite", action="store_true", help="Refresh existing F1 CSV files"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Compare saved CSVs without writing"
    )
    args = parser.parse_args()
    extraction.export_configs(
        STUDIES_DIR,
        STUDIES,
        STUDIES.keys(),
        validation_metrics,
        overwrite=args.overwrite,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
