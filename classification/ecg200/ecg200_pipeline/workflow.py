"""ECG200 data, reservoir features, and validation shared by the workflows."""

import os
from typing import Optional

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from bioqrc.selection import READOUT_CHOICES, READOUT_SPECIFIC_KEYS
from bioqrc.classical_reservoir import ClassicalReservoir, ClassicalReservoirConfig
from bioqrc.quantum_reservoir import QuantumReservoirConfig, SpatialQuantumReservoir
from bioqrc.experiments import PerSeriesMinMaxScaler, kfold_crossval
from bioqrc.readouts import build_readout_classifier
from bioqrc.utils import convert_to_density_sequence, normalize

from ecg200_pipeline.paths import (
    DATASET_PATH,
    EXPERIMENT_DIR,
    STUDIES_DIR as STUDIES_DIR,
)

SCRIPT_DIR = EXPERIMENT_DIR
READOUTS = READOUT_CHOICES
READOUT_KEYS = READOUT_SPECIFIC_KEYS
STUDY_NAMES = {
    "quantum": "quantum_ecg200_f1_balanced",
    "classical": "classical_ecg200_f1_balanced",
    "readout": "readout_layer_ecg200_f1_balanced",
}
TOP_CONFIG_NAMES = {
    "quantum": "quantum_reservoir_ecg200_top_configs_f1.csv",
    "classical": "classical_reservoir_ecg200_top_configs_f1.csv",
    "readout": "readout_layer_ecg200_top_configs_f1.csv",
}
CLASSICAL_BASE = {"input_dim": 1, "output_dim": 1, "connection_prob": 0.1}
QUANTUM_BASE = {
    "input_dim": 1,
    "n_reservoirs": 1,
    "virtual_nodes": 1,
    "poly_degree": 1,
    "beta": 1e-11,
    "max_energy": 1.0,
    "interaction_model": "xx",
    "local_field_scale": 1.0,
    "uniform_z_field": 0.0,
}


def load_data(train_only: bool = False):
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{DATASET_PATH} is missing; run python extract_ecg200.py first"
        )
    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train_01"]
        if not train_only:
            X_test = data["X_test"]
            y_test = data["y_test_01"]
    if X_train.shape != (100, 96) or set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Expected ECG200's 100 training records with labels 0 and 1")
    if train_only:
        return X_train, y_train
    if X_test.shape != (100, 96) or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Expected ECG200's 100 test records with labels 0 and 1")
    return X_train, y_train, X_test, y_test


@eqx.filter_jit
def _classical_states(X, reservoir):
    def run_one(record):
        _, states = reservoir(record.reshape(-1, 1))
        return states

    return jax.vmap(run_one)(X)


@eqx.filter_jit
def _quantum_measurements(config, record, seed):
    density = convert_to_density_sequence(record.reshape(-1, 1))
    _, measurements = SpatialQuantumReservoir(config, ranseed=seed)(density)
    return measurements.reshape(-1)


def make_features(paradigm: str, X, size: Optional[int], params: dict, seed: int):
    if paradigm == "readout":
        return np.asarray(X)
    if paradigm == "classical":
        config = ClassicalReservoirConfig(**CLASSICAL_BASE, nodes=size, **params)
        reservoir = ClassicalReservoir(config, seed=seed)
        scaled = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8)).fit_transform(X)
        states = np.asarray(_classical_states(jnp.asarray(scaled), reservoir))
        return states.reshape(len(X), -1)
    if paradigm == "quantum":
        config = QuantumReservoirConfig(**QUANTUM_BASE, n_qubits=size, **params)
        features = []
        for record in X:
            scaled = normalize(record, lower_bound=0.05, upper_bound=0.95)
            features.append(_quantum_measurements(config, jnp.asarray(scaled), seed))
        return np.asarray(features)
    raise ValueError(f"Unknown paradigm: {paradigm}")


def score_predictions(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def cross_validate(features, labels, readout: str, params: dict, seed: int):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    classifier = build_readout_classifier(readout, class_weight="balanced", **params)
    metrics = kfold_crossval(classifier, features, labels, splitter=folds)
    names = (
        "val_accuracy",
        "train_accuracy",
        "val_f1",
        "train_f1",
        "val_recall",
        "train_recall",
        "val_precision",
        "train_precision",
    )
    return {name: values.tolist() for name, values in zip(names, metrics)}
