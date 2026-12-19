"""Test ECG200 F1-selected configurations on the untouched UCR test split."""

import argparse
import csv
from pathlib import Path

from bioqrc.reporting import save_binary_reports as save_reports
from bioqrc.sweeps import append_result, weighted_result_path
from bioqrc.selection import choose_f1_readout
from bioqrc.readouts import build_readout_classifier

from ecg200_pipeline.workflow import (
    READOUT_KEYS,
    READOUTS,
    STUDIES_DIR,
    TOP_CONFIG_NAMES,
    load_data,
    make_features,
    score_predictions,
)

INTEGER_KEYS = {"n_estimators", "max_depth", "min_samples_leaf"}


def parse_args(paradigm: str):
    parser = argparse.ArgumentParser(description=f"Test ECG200 {paradigm} top configs")
    parser.add_argument("--readout", choices=READOUTS, default="linear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed-sweep",
        action="store_true",
        help="Write seed-specific reports and a resumable sweep CSV.",
    )
    parser.add_argument("--top-config-csv", default=TOP_CONFIG_NAMES[paradigm])
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to studies/ for sweeps and studies/testing_results/ otherwise.",
    )
    if paradigm == "quantum":
        parser.add_argument("--n-qubits", "--n_qubits", type=int, required=True)
    if paradigm == "classical":
        parser.add_argument("--nodes", type=int, required=True)
    return parser.parse_args()


def config_path(name: str):
    path = Path(name).expanduser()
    return STUDIES_DIR / path if path.parent == Path(".") else path


def load_configs(path: Path, paradigm: str):
    size_field = {"classical": "nodes", "quantum": "n_qubits"}.get(paradigm)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    configs = {}
    for row in rows:
        key = (row["readout"], row[size_field]) if size_field else (row["readout"],)
        configs[key] = row
    return configs


def choose_readout(configs, requested: str, group: tuple[str, ...]):
    return choose_f1_readout(configs, requested, group)


def readout_params(row, readout: str):
    return {
        key: int(row[key]) if key in INTEGER_KEYS else float(row[key])
        for key in READOUT_KEYS[readout]
        if row.get(key, "") != ""
    }


def run_test(paradigm: str):
    args = parse_args(paradigm)
    if args.seed_sweep and paradigm == "readout":
        raise SystemExit("The readout-only model has no reservoir seed to sweep.")
    path = config_path(args.top_config_csv)
    configs = load_configs(path, paradigm)
    size = (
        args.n_qubits
        if paradigm == "quantum"
        else args.nodes
        if paradigm == "classical"
        else None
    )
    group = (str(size),) if size is not None else ()
    readout = choose_readout(configs, args.readout, group)
    row = configs[(readout, *group)]
    reservoir_params = (
        {"tau": float(row["tau"])}
        if paradigm == "quantum"
        else {
            key: float(row[key])
            for key in ("input_scaling", "bias_scaling", "spectral_radius")
        }
        if paradigm == "classical"
        else {}
    )
    X_train, y_train, X_test, y_test = load_data()
    train_features = make_features(paradigm, X_train, size, reservoir_params, args.seed)
    test_features = make_features(paradigm, X_test, size, reservoir_params, args.seed)
    classifier = build_readout_classifier(
        readout, class_weight="balanced", **readout_params(row, readout)
    ).fit(train_features, y_train)
    y_pred = classifier.predict(test_features)
    metrics = score_predictions(y_test, y_pred)

    output_root = args.output_root or (
        STUDIES_DIR if args.seed_sweep else STUDIES_DIR / "testing_results"
    )
    if args.seed_sweep:
        if "linear" in args.readout:
            suffix = "linear"
        elif "svm" in args.readout:
            suffix = "svm"
        else:
            suffix = "rf"
        result_csv = weighted_result_path(output_root, path)
        report_dir = (
            output_root
            / f"weighted_reporting_plots_{path.stem}_{suffix}"
            / f"seed_{args.seed}"
        )
    else:
        output_dir = output_root / path.stem
        result_csv = output_dir / f"{paradigm}_testing_results.csv"
        report_dir = output_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    label = f"{paradigm}_{args.readout}" + (f"_{size}" if size else "")
    save_reports(y_test, y_pred, report_dir, label)
    result = {**row, "test_name": f"test_{paradigm}"}
    if args.seed_sweep:
        result.update({"reservoir_seed": args.seed, "readout_seed": 42})
    else:
        result["seed"] = args.seed
    result.update({f"test_{name}": value for name, value in metrics.items()})
    identity = {**row, "test_name": f"test_{paradigm}", "reservoir_seed": args.seed}
    append_result(
        result_csv,
        result,
        identity=identity if args.seed_sweep else None,
    )
    print(f"Readout: {readout}; test metrics: {metrics}")
    print(f"Results: {result_csv if args.seed_sweep else output_dir}")


if __name__ == "__main__":
    raise SystemExit("Run a paradigm-specific ECG200 testing script instead")
