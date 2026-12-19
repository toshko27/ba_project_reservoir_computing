import csv
import subprocess
import sys

import pytest

from bioqrc import sweeps


def test_resume_uses_winning_variant_and_last_scored_row(tmp_path):
    path = tmp_path / "top.csv"
    path.write_text(
        "readout,nodes,mean_val_f1\nlinear,100,0.8\nlinear_unscaled,100,0.9\n"
    )
    results = sweeps.weighted_result_path(tmp_path, path)
    results.write_text(
        "readout,nodes,mean_val_f1,reservoir_seed,readout_seed,test_f1\n"
        "linear_unscaled,100,0.9,42,42,0\n"
        "linear_unscaled,100,0.9,42,42,\n"
        "linear_unscaled,100,0.9,43,42,0.7\n"
        "linear_unscaled,100,0.9,43,99,0.7\n"
        "linear_unscaled,100,0.8,44,42,0.7\n"
    )
    state = sweeps.load_sweep_state("classical", path, tmp_path)

    def completed(config, rows, field, seed, paradigm):
        return sweeps.matching_result(config, rows, field, seed, {"readout_seed": "42"})

    runs, skipped = sweeps.pending_runs(
        ["linear"], [100], "classical", state, completed, None
    )
    assert skipped == 1
    assert runs == [("linear", 100, seed) for seed in range(43, 62)]


def test_replace_only_matching_seed(tmp_path):
    path = tmp_path / "results.csv"
    for seed, score in [(42, 0.1), (43, 0.2), (42, 0.3)]:
        identity = {"reservoir_seed": seed}
        sweeps.append_result(path, {**identity, "test_f1": score}, identity)
    with path.open(newline="") as handle:
        assert list(csv.reader(handle)) == [
            ["reservoir_seed", "test_f1"],
            ["43", "0.2"],
            ["42", "0.3"],
        ]


@pytest.mark.parametrize("jobs", [1, 2])
def test_command_failure_propagates(tmp_path, jobs):
    command = [sys.executable, "-c", "raise SystemExit(7)"]
    with pytest.raises(subprocess.CalledProcessError) as error:
        sweeps.run_commands([command], jobs, tmp_path)
    assert error.value.returncode == 7
