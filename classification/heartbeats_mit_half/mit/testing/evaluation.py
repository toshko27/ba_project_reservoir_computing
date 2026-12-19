"""Shared execution for MIT evaluation workers. Runners need no ML imports."""

import argparse

import matplotlib.pyplot as plt  # noqa: F401 - compatibility for display hooks
import mit.testing.common as common
from bioqrc.evaluation import test_scores
from bioqrc.readouts import build_readout_classifier
from bioqrc.reporting import (
    THREE_CLASSES,
    plot_confusion_matrix,
    report_per_class_metrics,
)
from mit.data import build_beat_dataset, load_train_test_split

READOUT_TITLES = {"linear": "Linear", "svm": "SVM", "rf": "Random Forest"}
CLASS_NAMES = list(THREE_CLASSES)


def parse_worker_args(model, *, normal_legacy=False):
    parser = argparse.ArgumentParser(
        description="Evaluate a selected MIT configuration."
    )
    if model == "classical":
        parser.add_argument("--nodes", type=int, default=100)
    elif model == "quantum":
        parser.add_argument("--n_qubits", type=int, default=5)
    choices = [
        name for variants in common.READOUT_FAMILIES.values() for name in variants
    ]
    parser.add_argument("--readout", choices=choices, default="linear")
    parser.add_argument("--seed", type=int, default=common.FIXED_SEED)
    parser.add_argument("--maxsize", type=int, default=3000)
    if normal_legacy:
        parser.set_defaults(f1=False, normal_split=True, reservoir_seed=None)
        return parser.parse_args()
    parser.add_argument(
        "--f1", action="store_true", help="Use F1-selected configurations."
    )
    if model in common.MODELS:
        parser.add_argument(
            "--reservoir-seed",
            type=int,
            help="Run an F1-selected reservoir seed sweep evaluation.",
        )
        parser.add_argument(
            "--normal-split", action="store_true", help="Sweep on the MIT normal split."
        )
    else:
        parser.set_defaults(reservoir_seed=None, normal_split=False)
    args = parser.parse_args()
    if args.normal_split and args.reservoir_seed is None:
        parser.error("--normal-split requires --reservoir-seed")
    return args


def compute_metrics(y_true, y_pred):
    metrics = test_scores(y_true, y_pred)
    for key, value in metrics.items():
        print(f"{key.removeprefix('test_').capitalize()}: {value:.4f}")
    return metrics


def save_evaluation(model, args, size, config, identity, y_true, y_pred):
    """Write both reports before marking the evaluation complete in its CSV."""
    family = common.readout_family(config["readout"])
    if identity is not None:
        directory = common.reports_dir(model, identity)
    elif args.f1:
        directory = common.f1_reports_dir(model, family, args.seed)
    else:
        directory = common.legacy_reports_dir(family, normal=args.normal_split)

    metrics = compute_metrics(y_true, y_pred)
    directory.mkdir(parents=True, exist_ok=True)
    report, matrix = common.report_filenames(model, family, size, args.maxsize)
    plot_confusion_matrix(y_true, y_pred, READOUT_TITLES[family], directory / matrix)
    report_per_class_metrics(y_true, y_pred, directory / report)

    if identity is not None:
        common.save_result(model, identity, metrics)
    elif args.f1:
        common.save_f1_result(model, config, args.maxsize, args.seed, metrics)
    else:
        common.append_legacy_result(
            model, config, args.maxsize, metrics, normal=args.normal_split
        )


def run_evaluation(model, args, *, size=None, transform=None):
    """Fit the selected readout on raw beats or worker-supplied reservoir features."""
    is_sweep = args.reservoir_seed is not None
    use_f1 = args.f1 or is_sweep
    configs = common.load_top_configs(model, f1=use_f1, normal=args.normal_split)
    family = common.readout_family(args.readout)
    config = common.select_top_config(configs, family, size, f1=use_f1)
    readout = config["readout"]
    params = common.readout_parameters(config)
    identity = None
    if is_sweep:
        identity = common.run_identity(
            model, config, args.maxsize, args.reservoir_seed, normal=args.normal_split
        )
        if readout == "rf":
            params["random_state"] = common.FIXED_SEED

    dataset = common.NORMAL_DATASET if args.normal_split else common.DATASET_PATH
    train, test = load_train_test_split(dataset)
    X_train, y_train, _ = build_beat_dataset(train, maxsize=args.maxsize)
    X_test, y_test, _ = build_beat_dataset(test, maxsize=args.maxsize)
    if transform is not None:
        X_train, X_test = transform(
            X_train,
            X_test,
            config,
            reservoir_seed=args.reservoir_seed if is_sweep else args.seed,
            pca_seed=common.FIXED_SEED if is_sweep else args.seed,
        )

    classifier = build_readout_classifier(readout, class_weight="balanced", **params)
    classifier = classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    print(f"Readout: {readout}")
    save_evaluation(model, args, size, config, identity, y_test, y_pred)
    print(f"Testing top configs of {readout} is done!")
