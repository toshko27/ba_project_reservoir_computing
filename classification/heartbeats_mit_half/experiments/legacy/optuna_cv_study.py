import argparse
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys
from pathlib import Path
from urllib.parse import urlparse

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import equinox as eqx
import jax.numpy as jnp
import joblib
import numpy as np
import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mit.paths import SOURCE_DATASET as DATASET_PATH

from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import build_dataset, group_kfold_crossval
from bioqrc.readouts import LinearMC, RFReadout, SVMReadout
from bioqrc.utils import convert_to_density_sequence, normalize

SCRIPT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "studies"
# DEFAULT_STUDY_NAME = "heartbeats_mit_half_singleobjective_multiclass"
# DEFAULT_STUDY_NAME = "heartbeats_mit_half_multiobjective_multiclass"
DEFAULT_STUDY_NAME = "quantum_mit_half_f1_multiclass_weighted"
READOUT_CHOICES = ("linear", "linear_unscaled", "svm_scaled", "svm_unscaled", "rf")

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


def storage_url_from_db_path(db_path: Path):
    return f"sqlite:///{db_path.resolve().as_posix()}"


def db_path_from_storage(storage: str):
    parsed = urlparse(storage)
    if parsed.scheme != "sqlite":
        raise ValueError(
            f"Only sqlite storage URLs are supported by this script, got: {storage}"
        )

    db_path_str = parsed.path
    if db_path_str.startswith("//"):
        db_path_str = db_path_str[1:]

    return Path(db_path_str)


def build_readout_classifier(readout_name: str, **kwargs):
    if readout_name == "linear":
        return LinearMC(**kwargs)
    if readout_name == "svm_scaled":
        return SVMReadout(scale_inputs=True, **kwargs)
    if readout_name == "svm_unscaled":
        return SVMReadout(scale_inputs=False, **kwargs)
    if readout_name == "rf":
        return RFReadout(**kwargs)
    raise ValueError(f"Unsupported readout: {readout_name}")


def build_default_db_path(study_dir: Path, study_name: str, readout_name: str):
    return study_dir / f"{study_name}_{readout_name}.sqlite3"


def write_base_config(study_dir: Path):
    base_config_path = study_dir / "base_config.json"
    base_config_path.write_text(json.dumps(BASE_CONFIG, indent=4))
    return base_config_path


def remove_existing_sqlite_files(db_path: Path):
    for candidate in (
        db_path,
        Path(f"{db_path}-shm"),
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-journal"),
    ):
        if candidate.exists():
            candidate.unlink()


def prepare_storage(args):
    study_dir = args.output_root.resolve() / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    base_config_path = write_base_config(study_dir)

    storage = args.storage
    if storage is None:
        db_path = build_default_db_path(
            study_dir=study_dir,
            study_name=args.study_name,
            readout_name=args.readout,
        )
        storage = storage_url_from_db_path(db_path)
    else:
        db_path = db_path_from_storage(storage)

    if db_path.exists():
        if args.overwrite_existing_db:
            remove_existing_sqlite_files(db_path)
        elif not args.resume_existing_db:
            raise FileExistsError(
                "Database already exists. Use --resume-existing-db to append to it "
                "or --overwrite-existing-db to delete it and start fresh: "
                f"{db_path}"
            )

    return study_dir, base_config_path, storage, db_path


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


def build_objective(
    train_split, cpus: int, seed: int, readout_name: str, n_qubits: int
):
    def objective(trial: optuna.Trial):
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
            classes=[0, 1, 2],
            binary=None,
            maxsize=50000,
            drop_last_column=True,
        )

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
        ) = group_kfold_crossval(
            readout_classifier=classifier,
            X=X,
            y=y,
            groups=groups,
            k=10,
        )

        mean_val_acc = float(np.mean(val_acc))
        mean_val_recall = float(np.mean(val_recall))
        mean_val_f1 = float(np.mean(val_f1))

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
        return mean_val_f1
        # return mean_val_acc, mean_val_recall
        # return mean_val_acc, mean_val_f1

    return objective


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run an Optuna multi-objective study for MIT heartbeat classification "
            "with in-memory QRC measurements and grouped cross-validation."
        )
    )
    parser.add_argument("--n-qubits", type=int)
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
    overwrite_group = parser.add_mutually_exclusive_group()
    overwrite_group.add_argument(
        "--resume-existing-db",
        action="store_true",
        help="Resume and append trials if the sqlite database already exists.",
    )
    overwrite_group.add_argument(
        "--overwrite-existing-db",
        action="store_true",
        help="Delete an existing sqlite database before starting the study.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {DATASET_PATH}")

    study_dir, base_config_path, storage, db_path = prepare_storage(args)
    train_split = load_train_split(DATASET_PATH)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        # directions=["maximize", "maximize"],
        direction=["maximize"],
        sampler=sampler,
        load_if_exists=args.resume_existing_db,
    )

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
