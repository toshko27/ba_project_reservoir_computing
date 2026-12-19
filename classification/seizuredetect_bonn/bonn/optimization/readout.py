import argparse
import os
from pathlib import Path


os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import optuna

from bioqrc import studies
from bioqrc.selection import READOUT_CHOICES
from bioqrc.experiments import kfold_crossval
from bioqrc.readouts import build_readout_classifier

from ..data import load_train_split
from ..paths import DATASET_PATH, STUDY_DIR
from .common import (
    prepare_sqlite_storage,
    record_trial_metrics,
)

DEFAULT_OUTPUT_ROOT = STUDY_DIR
# DEFAULT_STUDY_NAME = "heartbeats_mit_half_singleobjective_multiclass"
# DEFAULT_STUDY_NAME = "final_layer_seizure_bonn_multiobjective_multiclass"
DEFAULT_STUDY_NAME = "final_layer_seizure_bonn_f1_weighted"


def prepare_storage(args):
    study_dir, _, storage, db_path = prepare_sqlite_storage(args)
    return study_dir, storage, db_path


def build_objective(X_train, y_train, seed: int, readout_name: str):
    def objective(trial: optuna.Trial):
        print(f"Readout: {readout_name}")
        if readout_name in ("linear", "linear_unscaled"):
            beta = trial.suggest_float("beta", 1e-5, 1e2, log=True)
            kwargs = {"beta": beta}
            print(f"Trial {trial.number}: beta={beta}")
        elif readout_name == "rf":
            n_estimators = trial.suggest_int("n_estimators", 100, 500)
            max_depth = trial.suggest_int("max_depth", 2, 50)
            min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
            kwargs = {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
            }
            print(
                f"Trial {trial.number}: n_estimators={n_estimators}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf}"
            )
        elif readout_name in ("svm_scaled", "svm_unscaled"):
            C = trial.suggest_float("C", 1e-1, 5)
            kwargs = {"C": C}
            print(f"Trial {trial.number}: C={C}")
        else:
            kwargs = {}

        classifier = build_readout_classifier(readout_name, **kwargs)
        (
            val_acc,
            train_acc,
            val_f1,
            train_f1,
            val_recall,
            train_recall,
            val_precision,
            train_precision,
        ) = kfold_crossval(
            readout_classifier=classifier,
            X=X_train,
            y=y_train,
            k=10,
        )

        mean_val_acc, mean_val_recall, mean_val_f1 = record_trial_metrics(
            trial,
            readout_name,
            val_acc,
            train_acc,
            val_f1,
            train_f1,
            val_recall,
            train_recall,
            val_precision,
            train_precision,
        )

        print(
            f"Completed trial {trial.number}: "
            f"val_accuracy={mean_val_acc:.4f}, val_recall={mean_val_recall:.4f}"
        )
        # return mean_val_acc
        # return mean_val_acc, mean_val_recall
        # return mean_val_acc, mean_val_f1
        return mean_val_f1

    return objective


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run an Optuna multi-objective study for Bonn seizure classification "
            "with in-memory Classical RC measurements and grouped cross-validation."
        )
    )
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--study-name", type=str, default=DEFAULT_STUDY_NAME)
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--readout",
        type=str,
        choices=READOUT_CHOICES,
        default="linear",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    studies.add_storage_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")

    study_dir, storage, db_path = prepare_storage(args)
    X_train, y_train = load_train_split(DATASET_PATH, split_seed=args.split_seed)

    study = studies.create_seeded_study(args, storage)

    print(f"Using dataset: {DATASET_PATH}")
    print(f"Study folder: {study_dir}")
    print(f"Using readout: {args.readout}")
    print(f"Using storage: {storage}")
    print(f"Database path: {db_path}")
    print(f"Using study name: {args.study_name}")
    print(f"Existing trials in study: {len(study.trials)}")

    objective = build_objective(
        X_train=X_train, y_train=y_train, seed=args.seed, readout_name=args.readout
    )
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        n_jobs=1,
    )

    print(f"Study complete. Total trials: {len(study.trials)}")
    print(f"Number of Pareto-optimal trials: {len(study.best_trials)}")

    for best_trial in study.best_trials:
        print(
            "Pareto trial "
            f"{best_trial.number}: values={best_trial.values}, params={best_trial.params}"
        )


if __name__ == "__main__":
    main()
