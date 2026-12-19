import argparse
import os
from pathlib import Path

from sklearn.decomposition import PCA

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax
import optuna

from bioqrc import studies
from bioqrc.selection import READOUT_CHOICES
from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.experiments import PerSeriesMinMaxScaler, kfold_crossval
from bioqrc.readouts import build_readout_classifier

from ..data import load_train_split
from ..paths import DATASET_PATH, STUDY_DIR
from .common import (
    prepare_sqlite_storage,
    record_trial_metrics,
)

DEFAULT_OUTPUT_ROOT = STUDY_DIR
# DEFAULT_STUDY_NAME = "heartbeats_mit_half_singleobjective_multiclass"
# DEFAULT_STUDY_NAME = "classical_seizure_bonn_multiobjective_multiclass"
DEFAULT_STUDY_NAME = "classical_seizure_bonn_f1_weighted"


BASE_CONFIG = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}


def prepare_storage(args):
    return prepare_sqlite_storage(args, base_config=BASE_CONFIG)


@eqx.filter_jit
def generate_reservoir_data(X, reservoir):
    def run_one_record(record):
        record = record.reshape(-1, 1)
        _, states = reservoir(record)
        return states

    return jax.vmap(run_one_record)(X)


def build_objective(X_train, y_train, seed: int, readout_name: str, nodes: int = 100):
    def objective(trial: optuna.Trial):
        input_scaling = trial.suggest_float("input_scaling", 1e-2, 1, log=True)
        bias_scaling = trial.suggest_float("bias_scaling", 1e-5, 1, log=True)
        spectral_radius = trial.suggest_float("spectral_radius", 0.9, 1.5)
        print(f"Readout: {readout_name}")
        if readout_name in ("linear", "linear_unscaled"):
            beta = trial.suggest_float("beta", 1e-5, 1e2, log=True)
            kwargs = {"beta": beta}
            print(
                f"Trial {trial.number}: input_scaling={input_scaling}, bias_scaling={bias_scaling}, spectral_radius={spectral_radius}, beta={beta}"
            )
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
                f"Trial {trial.number}: input_scaling={input_scaling}, bias_scaling={bias_scaling}, spectral_radius={spectral_radius}, n_estimators={n_estimators}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf}"
            )
        elif readout_name in ("svm_scaled", "svm_unscaled"):
            C = trial.suggest_float("C", 1e-1, 5)
            kwargs = {"C": C}
            print(
                f"Trial {trial.number}: input_scaling={input_scaling}, bias_scaling={bias_scaling}, spectral_radius={spectral_radius}, C={C}"
            )
        else:
            kwargs = {}

        CUSTOM_CONFIGS = {
            "input_scaling": input_scaling,
            "bias_scaling": bias_scaling,
            "spectral_radius": spectral_radius,
            "nodes": nodes,
        }

        # Build the reservoir and generate reservoir states.
        config_kwargs = {**BASE_CONFIG, **CUSTOM_CONFIGS}
        config = ClassicalReservoirConfig(**config_kwargs)
        reservoir = ClassicalReservoir(config, seed)
        scaler = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8))

        # Preprocess the data and generate reservoir states for the training set.
        X_train_beats = scaler.fit_transform(X_train)
        reservoir_states = generate_reservoir_data(X_train_beats, reservoir)
        reservoir_states_reshaped = reservoir_states.reshape(
            reservoir_states.shape[0], -1
        )

        # Apply PCA to reduce dimensionality before classification
        print("Applying PCA to reduce dimensionality of reservoir states...")
        pca = PCA(n_components=200, svd_solver="randomized", random_state=seed)
        transfrormed_states = pca.fit_transform(reservoir_states_reshaped)
        print("PCA completed. Kfold cross-validation starting...")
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
            X=transfrormed_states,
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
            "Run an Optuna multi-objective study for Bonn seizure classification "
            "with in-memory Classical RC measurements and grouped cross-validation."
        )
    )
    parser.add_argument("--nodes", type=int, default=100)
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
        nodes=args.nodes,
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
