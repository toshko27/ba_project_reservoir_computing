"""Generate the saved normal split with the same beat windows as MIT half."""

import argparse

from mit.generate import generate_dataset

from .paths import DATASET_PATH, SOURCE_DATASET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    generate_dataset(SOURCE_DATASET, DATASET_PATH)
