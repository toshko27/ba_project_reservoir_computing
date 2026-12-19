"""Beat selection and model inputs shared by the MIT half workers."""

import pickle
from pathlib import Path

import jax.numpy as jnp

from bioqrc.experiments import PerSeriesMinMaxScaler, build_dataset
from bioqrc.utils import normalize


def load_train_test_split(dataset_path: Path):
    """Read the two saved splits in their original order."""
    with dataset_path.open("rb") as handle:
        train, test = pickle.load(handle)
    return train, test


def load_train_split(dataset_path: Path):
    train, _ = load_train_test_split(dataset_path)
    return train


def build_beat_dataset(split, maxsize: int = 50_000):
    """Keep the first maxsize beats per class, with their record IDs for grouped CV."""
    return build_dataset(
        measurements=split["beats"],
        labels=split["labels"],
        records=split["record_numbers"],
        classes=[0, 1, 2],
        binary=None,
        maxsize=maxsize,
        drop_last_column=False,
    )


def scale_classical_beats(X_train, X_test=None):
    """Scale each beat independently using its own minimum and maximum."""
    scaler = PerSeriesMinMaxScaler(feature_range=(-0.8, 0.8))
    train = scaler.fit_transform(X_train)
    if X_test is None:
        return train
    return train, scaler.fit_transform(X_test)


def normalize_quantum_beat(record):
    """Normalize in NumPy before converting to the JAX reservoir input dtype."""
    return jnp.asarray(normalize(record, lower_bound=0.05, upper_bound=0.95))
