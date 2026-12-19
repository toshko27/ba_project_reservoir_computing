import argparse
import os
from dataclasses import replace

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from bioqrc import reporting
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.readouts import build_readout_classifier
from bioqrc.utils import convert_to_density_sequence, normalize

from ..paths import DATASET_PATH, STUDY_DIR
from .common import (
    READOUT_CHOICES,
    append_test_result,
    compute_metrics,
    get_dir_and_title_string,
    higher_f1_readout,
    load_top_configs,
    load_train_test_split,
    plot_confusion_matrix as plot_confusion_matrix,
    readout_parameters,
    report_per_class_metrics as report_per_class_metrics,
    reservoir_seed_result_paths,
    resolve_top_config_csv,
    result_paths,
)

TOPCONFIG_CSV = STUDY_DIR / "quantum_reservoir_bonn_top_configs_f1.csv"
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


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))
    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)
    return measure


def generate_reservoir_data(X_train, config: QuantumReservoirConfig, ranseed: int):
    measurements = []
    for idx, record in enumerate(X_train):
        normalize_record = normalize(record, lower_bound=0.05, upper_bound=0.95)
        normalize_record = jnp.asarray(normalize_record)
        measure = get_measurements(config, normalize_record, ranseed)
        measurements.append(measure.reshape(-1))
        print(f"\r Progress {(idx + 1) / 4: .2f} %", end="")
    print("\n Generating reservoir measurements is done!")
    return np.asarray(measurements)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the best Bonn quantum configurations on the test dataset"
    )
    parser.add_argument("--n_qubits", type=int, default=5)
    parser.add_argument("--readout", choices=READOUT_CHOICES, default="linear")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Legacy train/test split seed (default: 42).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Train/test split seed; defaults to --seed.",
    )
    parser.add_argument(
        "--reservoir-seed",
        type=int,
        help="QRC coefficient seed; defaults to --seed. Explicit values use seed-sweep outputs.",
    )
    parser.add_argument(
        "--top-config-csv",
        default=TOPCONFIG_CSV.name,
        help="CSV filename in studies/, or an explicit path (default: F1 top configs)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    split_seed = args.seed if args.split_seed is None else args.split_seed
    reservoir_seed = args.seed if args.reservoir_seed is None else args.reservoir_seed
    top_config_csv = resolve_top_config_csv(args.top_config_csv, STUDY_DIR)
    configs = load_top_configs(top_config_csv, ("readout", "n_qubits"))
    group = str(args.n_qubits)
    readout_name = (
        args.readout
        if args.readout == "rf"
        else higher_f1_readout(configs, args.readout, group)[0]
    )
    row = configs[(readout_name, group)]
    reservoir_config = replace(
        BASE_RESERVOIR_CONFIG,
        n_qubits=int(row["n_qubits"]),
        tau=float(row["tau"]),
    )
    readout_dict = {"class_weight": "balanced", **readout_parameters(row, readout_name)}
    if readout_name == "rf":
        readout_dict["random_state"] = 42

    X_train, y_train, X_test, y_test = load_train_test_split(
        DATASET_PATH, split_seed=split_seed
    )
    train_measurements = generate_reservoir_data(
        X_train, config=reservoir_config, ranseed=reservoir_seed
    )
    test_measurements = generate_reservoir_data(
        X_test, config=reservoir_config, ranseed=reservoir_seed
    )
    classifier = build_readout_classifier(readout_name, **readout_dict)
    y_pred = classifier.fit(train_measurements, y_train).predict(test_measurements)
    print("Predictions done!")
    print(f"Readout: {readout_name}")
    metrics = compute_metrics(y_test, y_pred)

    suffix, title = get_dir_and_title_string(args.readout)
    result_csv, output_dir = result_paths(top_config_csv, STUDY_DIR, suffix)
    if args.reservoir_seed is not None:
        result_csv, output_dir = reservoir_seed_result_paths(
            result_csv, output_dir, reservoir_seed
        )
    reporting.save_classification_reports(
        y_test,
        y_pred,
        output_dir,
        model="quantum",
        suffix=f"{suffix}_n_qubits_{args.n_qubits}",
        title=title,
    )
    seeds = (
        {"split_seed": split_seed, "reservoir_seed": reservoir_seed, "readout_seed": 42}
        if args.reservoir_seed is not None
        else None
    )
    append_test_result(result_csv, row, metrics, test_name="test_quantum", seeds=seeds)
    print(f"Testing top configs of {readout_name} is done!")


if __name__ == "__main__":
    main()
