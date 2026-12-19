"""Compatibility entry point; implementation lives in the ecg200 package."""

from ecg200_pipeline.testing.quantum import *  # noqa: F401,F403
from ecg200_pipeline.testing.quantum import main

if __name__ == "__main__":
    main()
