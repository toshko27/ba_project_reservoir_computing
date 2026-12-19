"""Compatibility entry point for the Bonn F1 exporter."""

import sys
from pathlib import Path

if __package__ and "." in __package__:
    from ..bonn.optimization.extract import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bonn.optimization.extract import main


if __name__ == "__main__":
    main()
