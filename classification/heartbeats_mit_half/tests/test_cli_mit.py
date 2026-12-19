"""Public launchers should resolve the MIT package from any working directory."""

import subprocess
import sys
from pathlib import Path

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1]


def test_package_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from mit import paths

    assert paths.SCRIPT_DIR == EXPERIMENT
    assert paths.STUDY_DIR == EXPERIMENT / "studies"
    assert paths.PLOT_DIR == EXPERIMENT / "plots"
    assert paths.MIT_DATA_DIR == EXPERIMENT.parents[1] / "data" / "mitdb" / "half"


@pytest.mark.parametrize(
    "script, option",
    [
        ("run_optuna_studies_mit.py", "--target-complete-trials"),
        ("run_testing_topconfigs_mit.py", "--seed-sweep"),
        ("run_seed_sweep_mit.py", "--model"),
        ("extract_top_configs_mit.py", "--verify"),
    ],
)
def test_launcher_help_from_outside_experiment(script, option, tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(EXPERIMENT / script), "--help"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    assert option in result.stdout
