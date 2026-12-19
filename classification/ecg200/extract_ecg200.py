"""Compatibility entry point; implementation lives in the ecg200 package."""

from ecg200_pipeline.data import extract_ecg200

if __name__ == "__main__":
    extract_ecg200()
