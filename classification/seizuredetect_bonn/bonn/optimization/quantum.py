import argparse
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optuna

from bioqrc import studies
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import kfold_crossval
from bioqrc.readouts import build_readout_classifier
from bioqrc.utils import convert_to_density_sequence, normalize

from ..data import load_train_split
from ..paths import DATASET_PATH, STUDY_DIR
from .common import (
    prepare_sqlite_storage,
    record_trial_metrics,
)

DEFAULT_OUTPUT_ROOT = STUDY_DIR
# DEFAULT_STUDY_NAME = "seizure_bonn_singleobjective"
# DEFAULT_STUDY_NAME = "seizure_bonn_multiobjective_multiclass"
DEFAULT_STUDY_NAME = "quantum_seizure_bonn_f1_weighted"
READOUT_CHOICES = ("linear", "linear_unscaled", "rf", "svm_scaled", "svm_unscaled")

DROP_Q = True
BEFORE = 90
AFTER = 110

BASE_CONFIG = {
    "input_dim": 1,
    "n_reservoirs": 1,
    "virtual_nodes": 1,
    "poly_degree": 1,
    "beta": 1e-11,
    "max_energy": 1,
    "interaction_model": "xx",
    "local_field_scale": 1,
    "uniform_z_field": 0,
}


def prepare_storage(args):
    return prepare_sqlite_storage(args, base_config=BASE_CONFIG)


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))
    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)
    return measure


def generate_reservoir_data(X_train, config_kwargs, ranseed: int):
    config = QuantumReservoirConfig(**config_kwargs)
    measurements = []
    for idx, record in enumerate(X_train):
        normalize_record = normalize(record, lower_bound=0.05, upper_bound=0.95)
        normalize_record = jnp.asarray(normalize_record)
        measure = get_measurements(config, normalize_record, ranseed)
        # already reshaping here, because no function to handle reshaping as with
        # the other dataset
        measurements.append(measure.reshape(-1))
        print(f"\r Progress {(idx + 1) / 4: .2f} %", end="")
    return np.asarray(measurements)


def build_objective(X_train, y_train, seed: int, readout_name: str, n_qubits: int):
    def objective(trial: optuna.Trial):
        trial.set_user_attr("n_qubits", n_qubits)
        # n_qubits = trial.suggest_int("n_qubits", 2, 5)
        tau = trial.suggest_int("tau", 1, 100)
        print(f"Readout: {readout_name}")
        if readout_name == "linear":
            beta = trial.suggest_float("beta", 1, 1e2, log=True)
            # beta = 10
            kwargs = {"beta": beta}
            print(f"Trial {trial.number}: n_qubits={n_qubits}, tau={tau}, beta={beta}")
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
                f"Trial {trial.number}: n_qubits={n_qubits}, tau={tau}, n_estimators={n_estimators}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf}"
            )
        elif readout_name in ("svm_scaled", "svm_unscaled"):
            C = trial.suggest_float("C", 1e-1, 5)
            kwargs = {"C": C}
            print(f"Trial {trial.number}: n_qubits={n_qubits}, tau={tau}, C={C}")
        else:
            kwargs = {}

        config_kwargs = {
            **BASE_CONFIG,
            "n_qubits": n_qubits,
            "tau": tau,
        }

        print(f"Starting trial {trial.number}: n_qubits={n_qubits}, tau={tau}")

        measurements = generate_reservoir_data(X_train, config_kwargs, seed)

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
            X=measurements,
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
        return mean_val_f1

    return objective


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run an Optuna multi-objective study for MIT heartbeat classification "
            "with in-memory QRC measurements and grouped cross-validation."
        )
    )
    parser.add_argument("--n-qubits", type=int, required=True)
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

    study_dir, base_config_path, storage, db_path = prepare_storage(args)
    X_train, y_train = load_train_split(DATASET_PATH, split_seed=args.split_seed)

    study = studies.create_seeded_study(args, storage)

    print(f"Using dataset: {DATASET_PATH}")
    print(f"Study folder: {study_dir}")
    print(f"Saved base config: {base_config_path}")
    print(f"Using readout: {args.readout}")
    print(f"Using storage: {storage}")
    print(f"Database path: {db_path}")
    print(f"Using study name: {args.study_name}")
    print(f"Existing trials in study: {len(study.trials)}")

    objective = build_objective(
        X_train=X_train,
        y_train=y_train,
        seed=args.seed,
        readout_name=args.readout,
        n_qubits=args.n_qubits,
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
