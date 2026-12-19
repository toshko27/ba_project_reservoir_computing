"""INCART data and experiment locations."""

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
STUDY_DIR = EXPERIMENT_DIR / "studies"
REPORT_DIR = EXPERIMENT_DIR / "weighted_fragmentation_257"
DATA_DIR = EXPERIMENT_DIR.parents[1] / "data" / "incart" / "half"
SOURCE_DIR = DATA_DIR / "source"
RAW_DIR = SOURCE_DIR / "wfdb"
SOURCE_SPLIT = SOURCE_DIR / "incartdb_half_257_true.pkl"
LEGACY_SPLIT = SOURCE_DIR / "incartdb_half.pkl"
DATASET_PATH = DATA_DIR / "processed" / "incart_beats_257.pkl"
MEASUREMENTS_DIR = DATA_DIR / "measurements"
FRAGMENTATION_DIR = DATA_DIR / "fragmentation"
LEGACY_DIR = DATA_DIR / "legacy"
