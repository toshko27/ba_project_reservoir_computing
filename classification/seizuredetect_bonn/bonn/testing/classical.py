import argparse
import os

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
from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.experiments import PerSeriesMinMaxScaler
from bioqrc.readouts import build_readout_classifier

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

TOPCONFIG_CSV = STUDY_DIR / "classical_reservoir_bonn_top_configs_f1.csv"
BASE_CONFIG = {"input_dim": 1, "output_dim": 1, "connection_prob": 0.1}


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
        description="Evaluate the best Bonn classical configurations on the test dataset"
    )
    parser.add_argument("--nodes", type=int, default=100)
    parser.add_argument("--readout", choices=READOUT_CHOICES, default="linear")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Legacy seed for split and randomized PCA (default: 42).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Train/test split seed; defaults to --seed.",
    )
    parser.add_argument(
        "--reservoir-seed",
        type=int,
        help="CR weight seed; defaults to --seed. Explicit values use seed-sweep outputs.",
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
    configs = load_top_configs(top_config_csv, ("readout", "nodes"))
    group = str(args.nodes)
    readout_name = (
        args.readout
        if args.readout == "rf"
        else higher_f1_readout(configs, args.readout, group)[0]
    )
    row = configs[(readout_name, group)]
    reservoir_dict = {
        name: float(row[name])
        for name in ("input_scaling", "bias_scaling", "spectral_radius")
    }
    readout_dict = {"class_weight": "balanced", **readout_parameters(row, readout_name)}
    if readout_name == "rf":
        readout_dict["random_state"] = 42

    X_train, y_train, X_test, y_test = load_train_test_split(
        DATASET_PATH, split_seed=split_seed
    )
    scaler = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.fit_transform(X_test)

    reservoir = build_reservoir(reservoir_dict, nodes=args.nodes, seed=reservoir_seed)
    train_states = generate_reservoir_data(X_train, reservoir)
    test_states = generate_reservoir_data(X_test, reservoir)
    train_states.block_until_ready()
    test_states.block_until_ready()
    train_reshaped = train_states.reshape(train_states.shape[0], -1)
    test_reshaped = test_states.reshape(test_states.shape[0], -1)
    pca = PCA(n_components=200, svd_solver="randomized", random_state=args.seed)
    train_features = pca.fit_transform(train_reshaped)
    test_features = pca.transform(test_reshaped)

    classifier = build_readout_classifier(readout_name, **readout_dict)
    y_pred = classifier.fit(train_features, y_train).predict(test_features)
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
        model="classical",
        suffix=f"{suffix}_{args.nodes}_nodes",
        title=title,
    )
    seeds = (
        {
            "split_seed": split_seed,
            "reservoir_seed": reservoir_seed,
            "pca_seed": args.seed,
            "readout_seed": 42,
        }
        if args.reservoir_seed is not None
        else None
    )
    append_test_result(
        result_csv, row, metrics, test_name="test_classical", seeds=seeds
    )
    print(f"Testing top configs of {readout_name} is done!")


if __name__ == "__main__":
    main()
