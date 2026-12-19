import argparse
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import numpy as np
import optuna

from bioqrc.experiments import group_kfold_crossval
from bioqrc.readouts import build_readout_classifier
from mit.data import build_beat_dataset
from mit.optimization.common import (
    add_study_arguments,
    record_trial_metrics,
    run_study,
)

DEFAULT_STUDY_NAME = "final_layer_mit_f1_multiclass_weighted"


def build_objective(train_split, seed: int, readout_name: str):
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

        X_train_beats, y_train_labels, groups = build_beat_dataset(train_split)

        classifier = build_readout_classifier(readout_name, **kwargs)
        scores = group_kfold_crossval(
            readout_classifier=classifier,
            X=np.asarray(X_train_beats),
            y=np.asarray(y_train_labels),
            groups=groups,
            k=10,
        )
        return record_trial_metrics(trial, readout_name, *scores)

    return objective


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Maximize mean validation F1 for MIT heartbeat classification "
            "with the readout alone and grouped cross-validation."
        )
    )
    add_study_arguments(parser, DEFAULT_STUDY_NAME)
    parser.add_argument("--split-seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    run_study(args, build_objective)


if __name__ == "__main__":
    main()
