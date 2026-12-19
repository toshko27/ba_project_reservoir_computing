"""Shared CSV, metrics, and reporting helpers for Bonn top-config tests."""

import csv
from pathlib import Path

from bioqrc import reporting
from bioqrc.evaluation import compute_metrics as compute_metrics
from bioqrc.sweeps import append_result
from bioqrc.selection import (
    COMPARISON_GROUPS,
    READOUT_CHOICES as READOUT_CHOICES,
    READOUT_SPECIFIC_KEYS,
    compare_variants,
)

from ..data import load_train_test_split as load_train_test_split

RF_INTEGER_KEYS = frozenset({"n_estimators", "max_depth", "min_samples_leaf"})


def resolve_top_config_csv(name: str, study_dir: Path) -> Path:
    """Resolve a bare filename in studies/, or use an explicit path."""
    path = Path(name).expanduser()
    return study_dir / path if path.parent == Path(".") else path


def result_paths(top_config_csv: Path, study_dir: Path, readout_suffix: str):
    """Keep results from different top-config CSVs separate."""
    stem = top_config_csv.stem
    result_csv = study_dir / f"{stem}_testing_results_weighted.csv"
    report_group = (
        readout_suffix if stem.endswith("_top_configs") else f"{stem}_{readout_suffix}"
    )
    return result_csv, study_dir / f"weighted_reporting_plots_{report_group}"


def reservoir_seed_result_paths(
    result_csv: Path, output_dir: Path, reservoir_seed: int
) -> tuple[Path, Path]:
    """Keep reservoir-seed runs separate from the existing single-run reports."""
    return (
        result_csv.with_name(f"{result_csv.stem}_seed_sweep.csv"),
        output_dir / f"seed_{reservoir_seed}",
    )


def require_csv_field(row: dict[str, str], field_name: str) -> str:
    value = row.get(field_name, "")
    if value == "":
        raise ValueError(
            f"Missing required CSV field {field_name!r} in top config row."
        )
    return value


def load_top_configs(csv_path: Path, key_fields: tuple[str, ...]):
    with csv_path.open(newline="") as handle:
        return {
            tuple(require_csv_field(row, field) for field in key_fields): row
            for row in csv.DictReader(handle)
        }


def readout_parameters(row: dict[str, str], readout: str) -> dict[str, int | float]:
    return {
        name: int(value) if name in RF_INTEGER_KEYS else float(value)
        for name in READOUT_SPECIFIC_KEYS[readout]
        if (value := row.get(name, "")) != ""
    }


def higher_f1_readout(top_configs, readout: str, *group: str) -> tuple[str, float]:
    if readout not in COMPARISON_GROUPS:
        raise ValueError(
            "Comparison is only supported for linear/linear_unscaled and "
            "svm_scaled/svm_unscaled"
        )
    left, right = COMPARISON_GROUPS[readout]
    return compare_variants(
        readout,
        top_configs[(left, *group)],
        top_configs[(right, *group)],
        "mean_val_f1",
    )


def append_test_result(
    output_csv: Path,
    config_row: dict[str, str],
    test_metrics: dict[str, float],
    test_name: str,
    seeds: dict[str, int] | None = None,
) -> None:
    result_row = {**config_row, "test_name": test_name}
    if seeds is not None:
        result_row.update({name: str(value) for name, value in seeds.items()})
    identity = result_row.copy() if seeds is not None else None
    result_row.update({name: str(value) for name, value in test_metrics.items()})
    append_result(output_csv, result_row, identity)


def get_dir_and_title_string(name: str) -> tuple[str, str]:
    name = name.lower()
    if "svm" in name:
        return "svm", "SVM"
    if "linear" in name:
        return "linear", "Linear"
    if "forest" in name or "rf" in name:
        return "rf", "Random Forest"
    raise ValueError(f"Unsupported readout: {name}")


def plot_confusion_matrix(y_true, y_pred, readout_title: str, cm_plot_path: Path):
    reporting.plot_confusion_matrix(
        y_true, y_pred, readout_title, cm_plot_path, close=False
    )


def report_per_class_metrics(y_true, y_pred, report_csv_path: Path):
    reporting.report_per_class_metrics(y_true, y_pred, report_csv_path)
