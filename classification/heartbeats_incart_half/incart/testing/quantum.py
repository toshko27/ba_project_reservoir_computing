import argparse
import csv
import os
from dataclasses import replace
from pathlib import Path

from typing_extensions import TypeAlias

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax
import jax.numpy as jnp

from bioqrc import reporting
from bioqrc.selection import (
    COMPARISON_GROUPS,
    READOUT_CHOICES,
    READOUT_SPECIFIC_KEYS,
    compare_variants,
)
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.readouts import build_readout_classifier
from bioqrc.utils import convert_to_density_sequence, normalize

from ..data import load_data
from ..paths import STUDY_DIR, REPORT_DIR
from .common import (
    compute_metrics,
    get_dir_and_title_string,
    plot_confusion_matrix as plot_confusion_matrix,
    report_per_class_metrics as report_per_class_metrics,
)

ConfigRow: TypeAlias = dict[str, str]
FloatDict: TypeAlias = dict[str, float]

ReadoutValue: TypeAlias = int | float
ReadoutConfig: TypeAlias = dict[str, ReadoutValue]


TOPCONFIG_CSV = STUDY_DIR / "quantum_reservoir_mit_top_configs.csv"
TEST_RESULT_CSV = (
    STUDY_DIR / "quantum_reservoir_incart_top_configs_testing_results_weighted_257.csv"
)
RF_INTEGER_KEYS = frozenset({"n_estimators", "max_depth", "min_samples_leaf"})
BASE_RESERVOIR_CONFIG = QuantumReservoirConfig(
    n_qubits=1,
    input_dim=1,
    n_reservoirs=1,
    virtual_nodes=1,
    poly_degree=1,
    tau=1.0,
    beta=1e-11,
    max_energy=1.0,
    interaction_model="xx",
    local_field_scale=1.0,
    uniform_z_field=0.0,
)


def require_csv_field(row: ConfigRow, field_name: str) -> str:
    value = row.get(field_name, "")
    if value == "":
        raise ValueError(
            f"Missing required CSV field {field_name!r} in top config row."
        )
    return value


def load_top_configs_from_csv() -> dict[tuple[str, int], ConfigRow]:
    with TOPCONFIG_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        top_configs: dict[tuple[str, int], ConfigRow] = {}

        for raw_row in reader:
            row = dict(raw_row)
            readout = require_csv_field(row, "readout")
            n_qubits = int(require_csv_field(row, "n_qubits"))

            top_configs[(readout, n_qubits)] = row

        return top_configs


def build_reservoir_config(row: ConfigRow) -> QuantumReservoirConfig:
    return replace(
        BASE_RESERVOIR_CONFIG,
        n_qubits=int(require_csv_field(row, "n_qubits")),
        tau=float(require_csv_field(row, "tau")),
    )


def get_top_config_dicts(
    readout: str, n_qubits: int
) -> tuple[QuantumReservoirConfig, ReadoutConfig]:
    top_configs_by_group = load_top_configs_from_csv()
    key = (readout, int(n_qubits))

    try:
        row = top_configs_by_group[key]
    except KeyError:
        available = sorted(top_configs_by_group)
        raise KeyError(
            f"No top config found for readout={readout!r}, n_qubits={n_qubits}. "
            f"Available keys: {available}"
        ) from None

    reservoir_config = build_reservoir_config(row)

    readout_config = {
        name: (
            int(require_csv_field(row, name))
            if name in RF_INTEGER_KEYS
            else float(require_csv_field(row, name))
        )
        for name in READOUT_SPECIFIC_KEYS.get(readout, ())
        if row.get(name, "") != ""
    }

    return reservoir_config, readout_config


def get_higher_accuracy_readout(readout: str, n_qubits: int) -> tuple[str, float]:
    if readout not in COMPARISON_GROUPS:
        raise ValueError(
            "Comparison is only supported for linear/linear_unscaled and svm_scaled/svm_unscaled"
        )

    top_configs_by_group = load_top_configs_from_csv()
    left_readout, right_readout = COMPARISON_GROUPS[readout]

    left_key = (left_readout, int(n_qubits))
    right_key = (right_readout, int(n_qubits))

    missing = [key for key in (left_key, right_key) if key not in top_configs_by_group]
    if missing:
        available = sorted(top_configs_by_group)
        raise KeyError(
            f"Missing top config keys: {missing}. Available keys: {available}"
        )

    left_row = top_configs_by_group[left_key]
    right_row = top_configs_by_group[right_key]

    return compare_variants(readout, left_row, right_row, "val_accuracy")


def append_test_result(
    readout: str,
    n_qubits: int,
    test_metrics: FloatDict,
    test_name: str = "",
    dataset_size: int = 3000,
    output_csv: Path = TEST_RESULT_CSV,
) -> None:
    top_configs_by_group = load_top_configs_from_csv()
    key = (readout, int(n_qubits))

    if key not in top_configs_by_group:
        raise ValueError(
            f"No top configuration found in {TOPCONFIG_CSV} "
            f"for readout={readout!r}, n_qubits={n_qubits!r}"
        )

    result_row: ConfigRow = dict(top_configs_by_group[key])
    result_row["test_name"] = test_name
    result_row["maxsize"] = str(dataset_size)
    for metric_name, metric_value in test_metrics.items():
        result_row[metric_name] = str(metric_value)

    existing_rows: list[ConfigRow] = []
    fieldnames: list[str] = list(result_row.keys())

    if output_csv.exists():
        with output_csv.open(newline="") as handle:
            reader = csv.DictReader(handle)
            existing_rows = list(reader)
            if reader.fieldnames is not None:
                fieldnames = list(reader.fieldnames)

    for name in result_row:
        if name not in fieldnames:
            fieldnames.append(name)

    all_rows = existing_rows + [result_row]

    normalized_rows: list[ConfigRow] = [
        {fieldname: row.get(fieldname, "") for fieldname in fieldnames}
        for row in all_rows
    ]

    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(normalized_rows)


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))

    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)

    return measure.reshape(-1)


def generate_reservoir_data(X_input, config: QuantumReservoirConfig, ranseed: int):
    normalized = []
    for record in X_input:
        normalize_record = normalize(record, lower_bound=0.05, upper_bound=0.95)
        normalize_record = jnp.asarray(normalize_record)
        normalized.append(normalize_record)
    normalized = jnp.asarray(normalized)
    measurements = jax.vmap(lambda x: get_measurements(config, x, ranseed))(normalized)
    return measurements


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluating the best configurations from the Optuna studies on the test dataset"
        )
    )
    parser.add_argument("--n_qubits", type=int, default=5)
    parser.add_argument(
        "--readout",
        type=str,
        choices=READOUT_CHOICES,
        default="linear",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maxsize", type=int, default=3000)
    return parser.parse_args()


def main():
    args = parse_args()

    (X_train, y_train), (X_test, y_test) = load_data(args.maxsize)

    # Get the top configs for reservoir and readout
    if args.readout != "rf":
        readout_name, _ = get_higher_accuracy_readout(args.readout, args.n_qubits)
    else:
        readout_name = args.readout
    reservoir_config, readout_dict = get_top_config_dicts(readout_name, args.n_qubits)

    # Build reservoir and generate states
    train_measurements = generate_reservoir_data(
        X_train, config=reservoir_config, ranseed=args.seed
    )
    print("Measurments of training set are done!")
    test_measurements = generate_reservoir_data(
        X_test, config=reservoir_config, ranseed=args.seed
    )
    print("Measurments of testing set are done!")
    # Build classifier and compute predcitions
    # readout_dict = {"class_weight": "balanced", **readout_dict}
    readout_dict = {"class_weight": "balanced", **readout_dict, "random_state": 13}
    classifier = build_readout_classifier(readout_name, **readout_dict)
    classifier = classifier.fit(train_measurements, y_train)
    y_pred = classifier.predict(test_measurements)
    print("Predictions done!")
    print(f"Readout: {readout_name}")
    accuracy, recall, precision, f1_score = compute_metrics(y_test, y_pred)

    # Reporting detailed results
    readout_dir_suffix, readout_title = get_dir_and_title_string(args.readout)
    output_dir = REPORT_DIR / f"reporting_plots_{readout_dir_suffix}"
    reporting.save_classification_reports(
        y_test,
        y_pred,
        output_dir,
        model="quantum",
        suffix=f"{readout_dir_suffix}_{args.maxsize}_datasize_n_qubits_{args.n_qubits}",
        title=readout_title,
    )

    append_test_result(
        readout=readout_name,
        dataset_size=args.maxsize,
        n_qubits=args.n_qubits,
        test_metrics={
            "test_accuracy": accuracy,
            "test_recall": recall,
            "test_precision": precision,
            "test_f1": f1_score,
        },
        test_name="test_quantum",
    )
    print(f"Testing top configs of {readout_name} is done!")


if __name__ == "__main__":
    main()
