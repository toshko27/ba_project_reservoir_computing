"""Shared implementation for the three ECG200 Optuna entry points."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import optuna

from bioqrc.studies import study_db_filename
from ecg200_pipeline.workflow import (
    READOUTS,
    STUDIES_DIR,
    STUDY_NAMES,
    cross_validate,
    load_data,
    make_features,
)


def parse_args(paradigm: str):
    parser = argparse.ArgumentParser(description=f"Run ECG200 {paradigm} Optuna CV")
    parser.add_argument("--readout", choices=READOUTS, default="linear")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", default=STUDY_NAMES[paradigm])
    parser.add_argument("--output-root", type=Path, default=STUDIES_DIR)
    parser.add_argument("--resume-existing-db", action="store_true")
    if paradigm == "quantum":
        parser.add_argument("--n-qubits", type=int, required=True, choices=(2, 3, 4, 5))
    if paradigm == "classical":
        parser.add_argument("--nodes", type=int, required=True, choices=(100, 300, 500))
    args = parser.parse_args()
    if args.n_trials < 1:
        parser.error("--n-trials must be positive")
    return args


def suggest_readout_params(trial, readout: str):
    if readout in ("linear", "linear_unscaled"):
        return {"beta": trial.suggest_float("beta", 1e-5, 1e2, log=True)}
    if readout in ("svm_scaled", "svm_unscaled"):
        return {"C": trial.suggest_float("C", 1e-1, 5.0)}
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 50),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
    }


def suggest_reservoir_params(trial, paradigm: str):
    if paradigm == "quantum":
        return {"tau": trial.suggest_int("tau", 1, 100)}
    if paradigm == "classical":
        return {
            "input_scaling": trial.suggest_float("input_scaling", 1e-2, 1, log=True),
            "bias_scaling": trial.suggest_float("bias_scaling", 1e-5, 1, log=True),
            "spectral_radius": trial.suggest_float("spectral_radius", 0.9, 1.5),
        }
    return {}


def storage_path(args, paradigm: str, size: Optional[int]):
    study_dir = args.output_root.resolve() / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    nodes = size if paradigm == "classical" else None
    return study_dir / study_db_filename(args.study_name, args.readout, nodes)


def run_study(paradigm: str):
    args = parse_args(paradigm)
    size = (
        args.n_qubits
        if paradigm == "quantum"
        else args.nodes
        if paradigm == "classical"
        else None
    )
    db_path = storage_path(args, paradigm, size)
    if db_path.exists() and not args.resume_existing_db:
        raise FileExistsError(f"{db_path} exists; pass --resume-existing-db to append")

    X_train, y_train = load_data(train_only=True)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{db_path.as_posix()}",
        direction="maximize",
        load_if_exists=args.resume_existing_db,
    )
    expected = {
        "dataset": "ECG200",
        "metric": "positive_class_f1",
        "class_weight": "balanced",
        "cv_folds": 5,
        "cv_seed": args.seed,
    }
    for key, value in expected.items():
        previous = study.user_attrs.get(key)
        if previous is not None and previous != value:
            raise ValueError(f"Study {key}={previous!r}, requested {value!r}")
        study.set_user_attr(key, value)

    def objective(trial):
        trial.set_user_attr("readout", args.readout)
        if paradigm == "quantum":
            trial.set_user_attr("n_qubits", size)
        reservoir_params = suggest_reservoir_params(trial, paradigm)
        readout_params = suggest_readout_params(trial, args.readout)
        features = make_features(paradigm, X_train, size, reservoir_params, args.seed)
        scores = cross_validate(
            features, y_train, args.readout, readout_params, args.seed
        )
        for name, values in scores.items():
            trial.set_user_attr(f"{name}_folds", values)
            trial.set_user_attr(f"mean_{name}", float(np.mean(values)))
        return trial.user_attrs["mean_val_f1"]

    print(f"Study: {args.study_name}; database: {db_path}; readout: {args.readout}")
    study.optimize(objective, n_trials=args.n_trials)
    print(
        f"Completed trials: {sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)}"
    )


if __name__ == "__main__":
    raise SystemExit("Run a paradigm-specific ECG200 study script instead")
