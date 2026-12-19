"""Locations for the MIT normal split."""

from mit.paths import NORMAL_DATASET as DATASET_PATH
from mit.paths import NORMAL_DIR as SCRIPT_DIR

DATA_DIR = DATASET_PATH.parents[1]
SOURCE_DATASET = DATA_DIR / "source" / "mitdb_subclass_normal.pkl"
STUDY_DIR = SCRIPT_DIR / "studies"
PLOT_DIR = SCRIPT_DIR / "plots"
