import argparse
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import equinox as eqx
import jax.numpy as jnp
import joblib
import numpy as np
import optuna

from bioqrc import studies
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import build_dataset, group_kfold_crossval
from bioqrc.readouts import LinearReadout, SVMReadout
from bioqrc.studies import (
    db_path_from_storage as db_path_from_storage,
    remove_existing_sqlite_files as remove_existing_sqlite_files,
)
from bioqrc.utils import convert_to_density_sequence, normalize

from ..paths import LEGACY_SPLIT as DATASET_PATH, STUDY_DIR as DEFAULT_OUTPUT_ROOT

DEFAULT_STUDY_NAME = "heartbeats_mit_half_singleobjective"
# DEFAULT_STUDY_NAME = "heartbeats_incart_half_multiobjective"
READOUT_CHOICES = ("linear", "svm_scaled", "svm_unscaled")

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


def build_readout_classifier(feature_dim: int, readout_name: str):
    if readout_name == "linear":
        return LinearReadout(feature_dim, 1)
    if readout_name == "svm_scaled":
        return SVMReadout(scale_inputs=True)
    if readout_name == "svm_unscaled":
        return SVMReadout(scale_inputs=False)
    raise ValueError(f"Unsupported readout: {readout_name}")


def prepare_storage(args):
    return studies.prepare_sqlite_storage(args, base_config=BASE_CONFIG)


@eqx.filter_jit
def get_measurements(
    config: QuantumReservoirConfig, normalized_record: jnp.ndarray, ranseed: int
):
    record_density = convert_to_density_sequence(normalized_record.reshape((-1, 1)))
    reservoir = SpatialQuantumReservoir(config, ranseed=ranseed)
    reservoir, measure = reservoir(record_density)
    return measure


def process_record(record, config_kwargs, ranseed: int):
    labels = []
    measurements = []
    record_numbers = []
    config = QuantumReservoirConfig(**config_kwargs)

    signal = np.asarray(record["signal"])
    r_peaks = np.asarray(record["r_peaks"])
    categories = np.asarray(record["categories"])
    record_number = record["record"]

    for idx in range(len(r_peaks)):
        if DROP_Q and categories[idx] == 4:
            continue

        start = int(r_peaks[idx] - BEFORE)
        end = int(r_peaks[idx] + AFTER)

        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != BEFORE + AFTER:
            continue

        beat = normalize(beat, lower_bound=0.05, upper_bound=0.95)
        measures = get_measurements(config, beat, ranseed)

        measurements.append(np.asarray(measures))
        labels.append(int(categories[idx]))
        record_numbers.append(record_number)

    return {
        "record": record_number,
        "measurements": measurements,
        "labels": labels,
        "record_numbers": record_numbers,
    }


def generate_reservoir_data(split_data, config_kwargs, ranseed: int, max_workers: int):
    labels = []
    measurements = []
    record_numbers = []

    if max_workers <= 1:
        results = [
            process_record(record, config_kwargs=config_kwargs, ranseed=ranseed)
            for record in split_data
        ]
    else:
        mp_context = multiprocessing.get_context("spawn")
        worker_fn = partial(
            process_record,
            config_kwargs=config_kwargs,
            ranseed=ranseed,
        )

        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_context,
        ) as executor:
            results = list(executor.map(worker_fn, split_data))

    for i, result in enumerate(results, start=1):
        print(f"Finished record {result['record']} ({i}/{len(split_data)})")
        measurements.extend(result["measurements"])
        labels.extend(result["labels"])
        record_numbers.extend(result["record_numbers"])

    return {
        "measurements": measurements,
        "labels": labels,
        "record_numbers": record_numbers,
    }


def load_train_split(dataset_path: Path):
    with dataset_path.open("rb") as handle:
        train_data, _test_data = pickle.load(handle)
    return train_data


def build_objective(train_split, cpus: int, seed: int, readout_name: str):
    def objective(trial: optuna.Trial):
        n_qubits = trial.suggest_int("n_qubits", 2, 5)
        tau = trial.suggest_int("tau", 1, 40)

        config_kwargs = {
            **BASE_CONFIG,
            "n_qubits": n_qubits,
            "tau": tau,
        }

        print(
            f"Starting trial {trial.number}: "
            f"n_qubits={n_qubits}, tau={tau}, cpus={cpus}"
        )
        generated_data = generate_reservoir_data(
            split_data=train_split,
            config_kwargs=config_kwargs,
            ranseed=seed,
            max_workers=cpus,
        )

        labels = np.asarray(generated_data["labels"])
        measurements = np.asarray(generated_data["measurements"])
        records = np.asarray(generated_data["record_numbers"])

        X, y, groups = build_dataset(
            measurements,
            labels,
            records,
            classes=[0, 1],
            binary=True,
            maxsize=3000,
            positive_class=1,
            drop_last_column=True,
        )

        classifier = build_readout_classifier(X.shape[1], readout_name)
        (
            val_acc,
            train_acc,
            val_f1,
            train_f1,
            val_recall,
            train_recall,
            val_precision,
            train_precision,
        ) = group_kfold_crossval(
            readout_classifier=classifier,
            X=X,
            y=y,
            groups=groups,
            k=10,
        )

        mean_val_acc = float(np.mean(val_acc))
        mean_val_recall = float(np.mean(val_recall))

        trial.set_user_attr("mean_train_accuracy", float(np.mean(train_acc)))
        trial.set_user_attr("mean_train_recall", float(np.mean(train_recall)))
        trial.set_user_attr("mean_val_f1", float(np.mean(val_f1)))
        trial.set_user_attr("mean_val_precision", float(np.mean(val_precision)))
        trial.set_user_attr("mean_train_f1", float(np.mean(train_f1)))
        trial.set_user_attr("mean_train_precision", float(np.mean(train_precision)))
        trial.set_user_attr("readout", readout_name)
        trial.set_user_attr("val_accuracy_folds", val_acc.tolist())
        trial.set_user_attr("val_recall_folds", val_recall.tolist())
        trial.set_user_attr("val_f1_folds", val_f1.tolist())
        trial.set_user_attr("val_precision_folds", val_precision.tolist())
        trial.set_user_attr("train_accuracy_folds", train_acc.tolist())
        trial.set_user_attr("train_recall_folds", train_recall.tolist())

        print(
            f"Completed trial {trial.number}: "
            f"val_accuracy={mean_val_acc:.4f}, val_recall={mean_val_recall:.4f}"
        )
        return mean_val_acc
        # return mean_val_acc, mean_val_recall

    return objective


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run an Optuna multi-objective study for MIT heartbeat classification "
            "with in-memory QRC measurements and grouped cross-validation."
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
    parser.add_argument(
        "--cpus",
        type=int,
        default=min(2, max(1, joblib.cpu_count() - 1)),
    )
    parser.add_argument("--seed", type=int, default=42)
    studies.add_storage_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")

    study_dir, base_config_path, storage, db_path = prepare_storage(args)
    train_split = load_train_split(DATASET_PATH)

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
        train_split=train_split,
        cpus=args.cpus,
        seed=args.seed,
        readout_name=args.readout,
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
