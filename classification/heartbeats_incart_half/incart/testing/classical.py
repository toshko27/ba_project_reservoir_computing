import argparse
import csv
import os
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
from sklearn.decomposition import PCA

from bioqrc import reporting
from bioqrc.selection import (
    COMPARISON_GROUPS,
    READOUT_CHOICES,
    READOUT_SPECIFIC_KEYS,
    compare_variants,
)
from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.experiments import PerSeriesMinMaxScaler
from bioqrc.readouts import build_readout_classifier

from ..data import load_data
from ..paths import STUDY_DIR, REPORT_DIR
from .common import (
    compute_metrics,
    get_dir_and_title_string,
    plot_confusion_matrix as plot_confusion_matrix,
    report_per_class_metrics as report_per_class_metrics,
)

ConfigRow: TypeAlias = dict[str, str]
ConfigKey: TypeAlias = tuple[str, int]
FloatDict: TypeAlias = dict[str, float]

BASE_CONFIG = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}

TOPCONFIG_CSV = STUDY_DIR / "classical_reservoir_mit_top_configs.csv"
TEST_RESULT_CSV = (
    STUDY_DIR
    / "classical_reservoir_incart_top_configs_testing_results_weighted_257.csv"
)


def load_top_configs_from_csv() -> dict[ConfigKey, ConfigRow]:
    with TOPCONFIG_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return {(row["readout"], int(row["nodes"])): row for row in reader}


def get_top_config_dicts(
    readout: str, nodes: int
) -> tuple[dict[str, float], dict[str, float]]:
    top_configs_by_group = load_top_configs_from_csv()
    key = (readout, int(nodes))
    if key not in top_configs_by_group:
        raise ValueError(
            f"No top configuration found in {TOPCONFIG_CSV} for readout={readout!r}, nodes={nodes!r}"
        )

    row = top_configs_by_group[key]
    reservoir_config = {
        "input_scaling": float(row["input_scaling"]),
        "bias_scaling": float(row["bias_scaling"]),
        "spectral_radius": float(row["spectral_radius"]),
    }
    readout_config = {
        name: float(row[name])
        for name in READOUT_SPECIFIC_KEYS.get(readout, ())
        if row[name] != ""
    }

    return reservoir_config, readout_config


def get_higher_accuracy_readout(readout: str, nodes: int) -> tuple[str, float]:
    if readout not in COMPARISON_GROUPS:
        raise ValueError(
            "Comparison is only supported for linear/linear_unscaled and svm_scaled/svm_unscaled"
        )

    top_configs_by_group = load_top_configs_from_csv()
    left_readout, right_readout = COMPARISON_GROUPS[readout]
    left_key = (left_readout, int(nodes))
    right_key = (right_readout, int(nodes))

    if left_key not in top_configs_by_group or right_key not in top_configs_by_group:
        raise ValueError(
            f"Missing comparison rows in {TOPCONFIG_CSV} for nodes={nodes!r}: {left_readout!r}, {right_readout!r}"
        )

    left_row = top_configs_by_group[left_key]
    right_row = top_configs_by_group[right_key]
    return compare_variants(readout, left_row, right_row, "val_accuracy")


def append_test_result(
    readout: str,
    nodes: int,
    test_metrics: FloatDict,
    test_name: str = "",
    dataset_size: int = 3000,
    output_csv: Path = TEST_RESULT_CSV,
) -> None:
    top_configs_by_group = load_top_configs_from_csv()
    key = (readout, int(nodes))
    if key not in top_configs_by_group:
        raise ValueError(
            f"No top configuration found in {TOPCONFIG_CSV} for readout={readout!r}, nodes={nodes!r}"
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
def generate_reservoir_data(X, reservoir):
    def run_one_record(record):
        record = record.reshape(-1, 1)
        _, states = reservoir(record)
        return states

    return jax.vmap(run_one_record)(X)


def build_reservoir(reservoir_kwargs: dict, nodes: int, seed: int = 42):
    config_kwargs = {**BASE_CONFIG, **reservoir_kwargs, "nodes": nodes}
    reservoir_config = ClassicalReservoirConfig(**config_kwargs)
    reservoir = ClassicalReservoir(config=reservoir_config, seed=seed)
    print("Building reservoir finished!")
    return reservoir


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluating the best configurations from the Optuna studies on the test dataset"
        )
    )
    parser.add_argument("--nodes", type=int, default=100)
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
    # READOUT = "svm_scaled"
    # NODES = 100
    # SEED = 42

    (X_train, y_train), (X_test, y_test) = load_data(args.maxsize)

    scaler = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.fit_transform(X_test)

    # Get the top configs for reservoir and readout
    if args.readout != "rf":
        readout_name, _ = get_higher_accuracy_readout(args.readout, args.nodes)
    else:
        readout_name = args.readout
    reservoir_dict, readout_dict = get_top_config_dicts(readout_name, args.nodes)
    readout_dict = {"class_weight": "balanced", **readout_dict}

    # Build reservoir and generate states
    reservoir = build_reservoir(
        reservoir_kwargs=reservoir_dict, nodes=args.nodes, seed=args.seed
    )
    reservoir_train_states = generate_reservoir_data(X_train, reservoir)
    reservoir_test_states = generate_reservoir_data(X_test, reservoir)
    reservoir_train_states.block_until_ready()
    reservoir_test_states.block_until_ready()

    # Necessary reshaping
    train_reshaped = reservoir_train_states.reshape(reservoir_train_states.shape[0], -1)
    test_reshaped = reservoir_test_states.reshape(reservoir_test_states.shape[0], -1)

    # Dimensionality reduction
    pca = PCA(n_components=200, svd_solver="randomized", random_state=args.seed)
    train_transform = pca.fit_transform(train_reshaped)
    test_transform = pca.transform(test_reshaped)

    # Build classifier and compute predcitions
    classifier = build_readout_classifier(readout_name, **readout_dict)
    classifier = classifier.fit(train_transform, y_train)
    y_pred = classifier.predict(test_transform)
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
        model="classical",
        suffix=f"{readout_dir_suffix}_{args.nodes}_nodes_{args.maxsize}_datasize",
        title=readout_title,
    )

    append_test_result(
        readout=readout_name,
        dataset_size=args.maxsize,
        nodes=args.nodes,
        test_metrics={
            "test_accuracy": accuracy,
            "test_recall": recall,
            "test_precision": precision,
            "test_f1": f1_score,
        },
        test_name="test_classical",
    )
    print(f"Testing top configs of {readout_name} is done!")


if __name__ == "__main__":
    main()
