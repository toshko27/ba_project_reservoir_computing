"""Compatibility entry point for the MIT half reservoir seed sweep."""

import sys

from mit.testing.runner import main

if __name__ == "__main__":
    sys.exit(main(legacy_sweep=True))
