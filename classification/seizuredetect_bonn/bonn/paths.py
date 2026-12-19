"""Bonn inputs and outputs, anchored to the experiment directory."""

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
STUDY_DIR = SCRIPT_DIR / "studies"
DATA_DIR = SCRIPT_DIR.parents[1] / "data" / "bonn"
SOURCE_DIR = DATA_DIR / "source"
DATASET_PATH = DATA_DIR / "processed" / "seizure_data.pkl"
MEASUREMENTS_DIR = DATA_DIR / "measurements"
