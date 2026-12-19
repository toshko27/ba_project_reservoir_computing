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
import numpy as np
from sklearn.preprocessing import LabelEncoder

from bioqrc import reporting
from bioqrc.evaluation import metric_tuple as compute_metrics
from bioqrc.selection import (
    COMPARISON_GROUPS,
    READOUT_CHOICES,
    READOUT_SPECIFIC_KEYS,
    compare_variants,
)
from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.experiments import PerSeriesMinMaxScaler
from bioqrc.readouts import build_readout_classifier

from ecg200_pipeline.paths import DATASET_PATH, STUDIES_DIR

ConfigRow: TypeAlias = dict[str, str]
ConfigKey: TypeAlias = tuple[str, int]
FloatDict: TypeAlias = dict[str, float]

BASE_CONFIG = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}

TOPCONFIG_CSV = STUDIES_DIR / "classical_reservoir_mit_top_configs.csv"
fragment = 0
TEST_RESULT_CSV = (
    STUDIES_DIR
    / f"classical_reservoir_ecg200_top_configs_testing_results_weighted_fragmentation_0{fragment}.csv"
)
DATASET_PATH = str(DATASET_PATH)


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


def load_train_split(dataset_path: Path):
    data = np.load(dataset_path)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    le = LabelEncoder()

    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    return X_train, y_train_enc, X_test, y_test_enc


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


def get_dir_and_title_string(name):
    name_l = str(name).lower()
    if "svm" in name_l:
        return "svm", "SVM"
    if "linear" in name_l:
        return "linear", "Linear"
    if "forest" in name_l or "rf" in name_l:
        return "rf", "Random Forest"
    return None


def plot_confusion_matrix(y_true, y_pred, readout_title: str, cm_plot_path: Path):
    reporting.plot_confusion_matrix(
        y_true,
        y_pred,
        readout_title,
        cm_plot_path,
        class_names=reporting.TWO_CLASSES,
        close=False,
    )


def report_per_class_metrics(y_true, y_pred, report_csv_path: Path):
    reporting.report_per_class_metrics(
        y_true, y_pred, report_csv_path, class_names=reporting.TWO_CLASSES
    )


def main():
    args = parse_args()
    # READOUT = "svm_scaled"
    # NODES = 100
    # SEED = 42

    # Load and preprocess datasets
    X_train, y_train, X_test, y_test = load_train_split(DATASET_PATH)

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
    # pca = PCA(n_components=200, svd_solver="randomized", random_state=args.seed)
    # train_transform = pca.fit_transform(train_reshaped)
    # test_transform = pca.transform(test_reshaped)

    # Build classifier and compute predcitions
    classifier = build_readout_classifier(readout_name, **readout_dict)
    classifier = classifier.fit(train_reshaped, y_train)
    y_pred = classifier.predict(test_reshaped)
    print("Predictions done!")
    print(f"Readout: {readout_name}")
    accuracy, recall, precision, f1_score = compute_metrics(y_test, y_pred)

    # Reporting detailed results
    readout_dir_suffix, readout_title = get_dir_and_title_string(args.readout)
    output_dir = (
        Path(f"weighted_fragmentation_0{fragment}")
        / f"reporting_plots_{readout_dir_suffix}"
    )
    reporting.save_classification_reports(
        y_test,
        y_pred,
        output_dir,
        model="classical",
        suffix=f"{readout_dir_suffix}_{args.nodes}_nodes_{args.maxsize}_datasize",
        title=readout_title,
        class_names=reporting.TWO_CLASSES,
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
