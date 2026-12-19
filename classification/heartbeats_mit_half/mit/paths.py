"""Filesystem locations for the MIT half experiment, independent of the working directory."""

from __future__ import annotations

from pathlib import Path

from bioqrc.studies import study_db_filename as study_db_filename

SCRIPT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPT_DIR.parents[1]
STUDY_DIR = SCRIPT_DIR / "studies"
PLOT_DIR = SCRIPT_DIR / "plots"

MIT_DATA_DIR = REPO_ROOT / "data" / "mitdb" / "half"
SOURCE_DATASET = MIT_DATA_DIR / "source" / "mitdb.pkl"
DATASET_PATH = MIT_DATA_DIR / "processed" / "mitdb_beats.pkl"
FRAGMENTATION_DIR = MIT_DATA_DIR / "fragmentation"
MEASUREMENTS_DIR = MIT_DATA_DIR / "measurements"
LEGACY_DIR = MIT_DATA_DIR / "legacy"

# The normal split shares the sweep runner but has its own data and reports.
NORMAL_DIR = SCRIPT_DIR.parent / "heartbeats_mit_half_normal"
NORMAL_DATASET = (
    REPO_ROOT
    / "data"
    / "mitdb"
    / "half_normal"
    / "processed"
    / "mitdb_beats_normal.pkl"
)
