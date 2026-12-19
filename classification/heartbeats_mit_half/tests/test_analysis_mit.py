"""Check notebook startup without running analysis or loading experiment data."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    Path("analysis/robustness/seed_robustness.ipynb"),
    Path("analysis/baselines/baselines_mit.ipynb"),
}
for directory in (
    "analysis/baselines",
    "analysis/optimization",
    "analysis/testing",
    "analysis/robustness",
    "experiments/legacy/studies",
):
    NOTEBOOKS.update(
        path.relative_to(EXPERIMENT)
        for path in (EXPERIMENT / directory).glob("*.ipynb")
    )


@pytest.mark.parametrize("relative", sorted(NOTEBOOKS), ids=str)
@pytest.mark.parametrize("start", ["experiment", "notebook"])
def test_notebook_setup_paths(relative, start):
    notebook = EXPERIMENT / relative
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    first = next(cell for cell in cells if cell["cell_type"] == "code")
    setup = "".join(first["source"])
    cwd = EXPERIMENT if start == "experiment" else notebook.parent
    # A fresh isolated interpreter prevents imports cached by pytest or a
    # previous notebook from hiding a missing sys.path entry.
    checks = """
import sys
from pathlib import Path
expected = Path(sys.argv[1])
assert MIT_DIR == expected, MIT_DIR
assert STUDY_DIR == expected / "studies", STUDY_DIR
assert PLOT_DIR == expected / "plots", PLOT_DIR
assert str(expected) in sys.path, sys.path
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", setup + "\n" + checks, str(EXPERIMENT)],
        cwd=cwd,
        check=True,
    )


def test_quantum_ranking_uses_recorded_sizes(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from analysis.optimization import rankings

    name = rankings.STUDIES["quantum"][1]
    folder = tmp_path / name
    folder.mkdir()
    db = folder / f"{name}_svm_unscaled.sqlite3"
    db.touch()

    def trials(path, study_name):
        assert (path, study_name) == (db, name)
        for number, size, score in [(225, 4, 0.6), (300, 5, 0.7)]:
            attrs = {
                "readout": "svm_unscaled",
                "n_qubits": size,
                "val_accuracy_folds": [0.6, 0.8],
                "mean_val_precision": 0.5,
                "val_recall_folds": [0.3, 0.5],
            }
            yield number, score, {"tau": 5, "C": 1.0}, attrs

    monkeypatch.setattr(rankings, "completed_trials", trials)
    frame = rankings.ranked_trials("quantum", tmp_path)
    assert list(frame.index) == [1, 2]
    assert list(frame["trial_number"]) == [300, 225]
    assert list(frame["n_qubits"]) == [5, 4]


@pytest.mark.parametrize(
    "filename", ["classical_extract_top_configs_mit.py", "extract_top_configs_mit.py"]
)
def test_archived_extractors_prefer_regenerated_trials(filename, tmp_path, monkeypatch):
    import runpy

    archive = EXPERIMENT / "experiments" / "legacy" / "studies"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", [filename])
    main = runpy.run_path(str(archive / filename))["main"]
    exports = tmp_path / "exports"
    exports.mkdir()
    source = exports / "classical_reservoir_mit_all_trials.csv"
    source.write_text(
        "readout,nodes,input_scaling,bias_scaling,spectral_radius,beta,"
        "val_accuracy,val_recall,mean_val_f1,mean_val_precision,trial_number\n"
        "linear,100,0.8,0.1,1.1,0.5,0.9,0.7,0.6,0.8,11\n"
    )
    main.__globals__.update(
        EXPORT_DIR=exports,
        STUDY_DIR=tmp_path,
        INPUT_CSV=tmp_path / source.name,
        OUTPUT_CSV=exports / "classical_reservoir_mit_top_configs.csv",
    )
    main()
    (result,) = exports.glob("*top_configs*.csv")
    assert result.read_text().splitlines()[1].startswith("linear,100,0.8,")
    with pytest.raises(FileExistsError):
        main()
