"""Compatibility entry point for exporting ECG200 F1 configurations."""

import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_DIR))

from ecg200_pipeline.optimization.extract import main

if __name__ == "__main__":
    main()
