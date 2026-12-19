import argparse
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

from bioqrc import reporting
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
    resolve_top_config_csv,
    result_paths,
)

TOPCONFIG_CSV = STUDY_DIR / "final_layer_bonn_top_configs_f1.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the best Bonn readout-layer configurations on the test dataset"
    )
    parser.add_argument("--readout", choices=READOUT_CHOICES, default="linear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Train/test split seed; defaults to --seed.",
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
    top_config_csv = resolve_top_config_csv(args.top_config_csv, STUDY_DIR)
    configs = load_top_configs(top_config_csv, ("readout",))
    readout_name = (
        args.readout
        if args.readout == "rf"
        else higher_f1_readout(configs, args.readout)[0]
    )
    row = configs[(readout_name,)]
    readout_dict = {"class_weight": "balanced", **readout_parameters(row, readout_name)}

    X_train, y_train, X_test, y_test = load_train_test_split(
        DATASET_PATH, split_seed=split_seed
    )
    classifier = build_readout_classifier(readout_name, **readout_dict)
    y_pred = classifier.fit(X_train, y_train).predict(X_test)
    print("Predictions done!")
    print(f"Readout: {readout_name}")
    metrics = compute_metrics(y_test, y_pred)

    suffix, title = get_dir_and_title_string(args.readout)
    result_csv, output_dir = result_paths(top_config_csv, STUDY_DIR, suffix)
    reporting.save_classification_reports(
        y_test,
        y_pred,
        output_dir,
        model="final_layer",
        suffix=f"{suffix}",
        title=title,
    )
    append_test_result(result_csv, row, metrics, test_name="test_final_layer")
    print(f"Testing top configs of {readout_name} is done!")


if __name__ == "__main__":
    main()
