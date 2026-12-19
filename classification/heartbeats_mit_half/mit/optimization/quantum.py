import argparse
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optuna

from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import group_kfold_crossval
from bioqrc.readouts import build_readout_classifier
from bioqrc.utils import convert_to_density_sequence
from mit.data import build_beat_dataset, normalize_quantum_beat
from mit.optimization.common import (
    add_study_arguments,
    record_trial_metrics,
    run_study,
)

DEFAULT_STUDY_NAME = "quantum_mit_half_f1_multiclass_weighted"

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
        measure = get_measurements(config, normalize_quantum_beat(record), ranseed)
        # reshape
        measurements.append(measure.reshape(-1))
        print(f"\r Progress {(idx + 1) / X_train.shape[0] * 100: .2f} %", end="")
    print("\nFinished generating reservoir data.")
    return np.asarray(measurements)


def build_objective(
    train_split, cpus: int, seed: int, readout_name: str, n_qubits: int
):
    def objective(trial: optuna.Trial):
        trial.set_user_attr("n_qubits", n_qubits)
        # n_qubits = trial.suggest_int("n_qubits", 2, 5)
        tau = trial.suggest_int("tau", 1, 100)
        print(f"Readout: {readout_name}")
        if readout_name in ("linear", "linear_unscaled"):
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

        print(
            f"Starting trial {trial.number}: "
            f"n_qubits={n_qubits}, tau={tau}, cpus={cpus}"
        )

        X_train_beats, y_train_labels, groups = build_beat_dataset(train_split)

        measurements = generate_reservoir_data(X_train_beats, config_kwargs, seed)

        classifier = build_readout_classifier(readout_name, **kwargs)
        scores = group_kfold_crossval(
            readout_classifier=classifier,
            X=measurements,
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
            "with a quantum reservoir and grouped cross-validation."
        )
    )
    parser.add_argument("--n-qubits", type=int)
    add_study_arguments(parser, DEFAULT_STUDY_NAME)
    return parser.parse_args()


def main():
    args = parse_args()
    run_study(
        args,
        build_objective,
        base_config=BASE_CONFIG,
        cpus=args.cpus,
        n_qubits=args.n_qubits,
    )


if __name__ == "__main__":
    main()
