import argparse
import os

import jax
from sklearn.decomposition import PCA

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=12"
)

import equinox as eqx
import numpy as np
import optuna

from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.experiments import group_kfold_crossval
from bioqrc.readouts import build_readout_classifier
from mit.data import build_beat_dataset, scale_classical_beats
from mit.optimization.common import (
    add_study_arguments,
    record_trial_metrics,
    run_study,
)

DEFAULT_STUDY_NAME = "classical_mit_half_f1_multiclass_weighted"

BASE_CONFIG = {
    "input_dim": 1,
    "output_dim": 1,
    "connection_prob": 0.1,
}


@eqx.filter_jit
def generate_reservoir_data(X, reservoir):
    def run_one_record(record):
        record = record.reshape(-1, 1)
        _, states = reservoir(record)
        return states

    return jax.vmap(run_one_record)(X)


def build_objective(
    train_split, cpus: int, seed: int, readout_name: str, nodes: int = 100
):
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
        X_train_beats, y_train_labels, groups = build_beat_dataset(train_split)

        # Build the reservoir and generate reservoir states.
        config_kwargs = {**BASE_CONFIG, **CUSTOM_CONFIGS}
        config = ClassicalReservoirConfig(**config_kwargs)
        reservoir = ClassicalReservoir(config, seed)

        # Preprocess the data and generate reservoir states for the training set.
        X_train_beats = scale_classical_beats(X_train_beats)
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
        scores = group_kfold_crossval(
            readout_classifier=classifier,
            X=transfrormed_states,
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
            "with a classical reservoir and grouped cross-validation."
        )
    )
    parser.add_argument("--nodes", type=int, default=100)
    add_study_arguments(parser, DEFAULT_STUDY_NAME)
    return parser.parse_args()


def main():
    args = parse_args()
    run_study(
        args,
        build_objective,
        base_config=BASE_CONFIG,
        cpus=args.cpus,
        nodes=args.nodes,
    )


if __name__ == "__main__":
    main()
