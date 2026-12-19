"""Compatibility entry point; implementation lives in the ecg200 package."""

from ecg200_pipeline.testing.classical import *  # noqa: F401,F403
from ecg200_pipeline.testing.classical import main

if __name__ == "__main__":
    main()
