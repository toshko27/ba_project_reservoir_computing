"""Run F1-selected configurations on the normal split."""

from mit.testing.runner import main


def sweep():
    return main(legacy_sweep=True, normal=True)


def testing():
    return main(normal=True)
