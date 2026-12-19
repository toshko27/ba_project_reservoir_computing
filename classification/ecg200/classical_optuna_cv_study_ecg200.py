"""Compatibility entry point; implementation lives in the ecg200 package."""

from ecg200_pipeline.optimization.common import run_study

if __name__ == "__main__":
    run_study("classical")
