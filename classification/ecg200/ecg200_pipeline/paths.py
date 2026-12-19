"""Filesystem locations for the ECG200 experiment, independent of the working directory."""

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "ecg200"
DATASET_DIR = DATA_DIR / "processed"
DATASET_PATH = DATASET_DIR / "ECG200_extracted.npz"
SOURCE_ARCHIVE = DATA_DIR / "source" / "ECG200.zip"
STUDIES_DIR = EXPERIMENT_DIR / "studies"
PLOT_DIR = EXPERIMENT_DIR / "plots"
