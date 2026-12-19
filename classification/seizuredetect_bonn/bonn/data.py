"""Prepare Bonn signals and reproduce the original 80/20 split."""

import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .paths import DATASET_PATH, SOURCE_DIR

LABEL_MAP = {"Z": 0, "O": 0, "N": 1, "F": 1, "S": 2}


def preprocess(source_dir: Path, output: Path):
    files = sorted(source_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No Bonn signals in {source_dir}")
    signals = np.stack([np.loadtxt(path, dtype=np.float32) for path in files])
    labels = np.array([LABEL_MAP[path.name[0]] for path in files], dtype=np.int64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump((signals, labels), handle, protocol=4)


def load_train_test_split(dataset_path: Path, split_seed: int = 42):
    with dataset_path.open("rb") as handle:
        X_data, y_data = pickle.load(handle)
    y_encoded = LabelEncoder().fit_transform(y_data)
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_encoded, test_size=0.2, random_state=split_seed
    )
    return X_train, y_train, X_test, y_test


def load_train_split(dataset_path: Path, split_seed: int = 42):
    X_train, y_train, _, _ = load_train_test_split(dataset_path, split_seed)
    return X_train, y_train


def main():
    preprocess(SOURCE_DIR, DATASET_PATH)


if __name__ == "__main__":
    main()
