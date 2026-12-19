"""Build the same capped three-class inputs for each INCART worker."""

import pickle
from bioqrc.experiments import build_dataset
from .paths import DATASET_PATH


def prepare_split(split, maxsize):
    features, labels, _ = build_dataset(
        measurements=split["beats"],
        labels=split["labels"],
        records=split["record_numbers"],
        classes=[0, 1, 2],
        binary=None,
        maxsize=maxsize,
        drop_last_column=False,
    )
    return features, labels


def load_data(maxsize, dataset_path=DATASET_PATH):
    with dataset_path.open("rb") as handle:
        train, test = pickle.load(handle)
    return prepare_split(train, maxsize), prepare_split(test, maxsize)
