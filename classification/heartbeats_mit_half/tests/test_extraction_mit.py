"""Verify MIT F1 extraction against small, isolated Optuna studies."""

from pathlib import Path

import optuna
import pytest
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import TrialState, create_trial


@pytest.fixture(autouse=True)
def experiment_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_reader_scopes_completed_trials_without_modifying_database(tmp_path):
    from mit.optimization.trials import completed_trials

    path = tmp_path / "multiple studies.sqlite3"
    with pytest.raises(FileNotFoundError):
        list(completed_trials(path, "wanted"))
    assert not path.exists()
    url = f"sqlite:///{path}"
    other = optuna.create_study(
        storage=url, study_name="other", directions=["maximize", "maximize"]
    )
    other.add_trial(create_trial(values=[1.0, 0.9]))
    study = optuna.create_study(storage=url, study_name="wanted", direction="maximize")
    study.add_trial(create_trial(state=TrialState.FAIL))
    study.add_trial(create_trial(state=TrialState.PRUNED, value=0.99))
    attrs = {"readout": "linear", "n_qubits": 3, "val_f1_folds": [0.5, 1.0]}
    study.add_trial(
        create_trial(
            value=0.75,
            params={"tau": 7, "beta": 1.5},
            distributions={
                "tau": IntDistribution(1, 100),
                "beta": FloatDistribution(1, 100),
            },
            user_attrs=attrs,
        )
    )
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert list(completed_trials(path, "wanted")) == [
        (2, 0.75, {"tau": 7, "beta": 1.5}, attrs)
    ]
    with pytest.raises(ValueError):
        list(completed_trials(path, "absent"))
    with pytest.raises(ValueError, match="objective"):
        list(completed_trials(path, "other"))
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.fixture
def extractor(monkeypatch):
    from mit.optimization import extract as module

    monkeypatch.setattr(
        module,
        "SIZES",
        {
            "classical": ("--nodes", (100,)),
            "quantum": ("--n-qubits", (2, 3)),
            "readout": (None, (None,)),
        },
    )
    return module


def trial(number, score, readout, params, **attrs):
    return (
        number,
        score,
        params,
        {
            "readout": readout,
            "val_accuracy_folds": [0.25, 0.75],
            "val_recall_folds": [0.5, 1.0],
            "mean_val_f1": score,
            "mean_val_precision": 0.625,
            **attrs,
        },
    )


def test_quantum_groups_by_qubit_attribute_and_breaks_f1_ties_by_number(
    extractor, tmp_path, monkeypatch
):
    monkeypatch.setattr(extractor, "READOUTS", ("linear",))
    trials = [
        trial(7, 0.8, "linear", {"tau": 1, "beta": 1.0}, n_qubits=2),
        trial(3, 0.7, "linear", {"tau": 2, "beta": 1.5}, n_qubits=3),
        trial(2, 0.8, "linear", {"tau": 3, "beta": 2.0}, n_qubits=2),
        trial(1, 0.6, "linear", {"tau": 4, "beta": 2.5}, n_qubits=3),
    ]
    monkeypatch.setattr(extractor, "completed_trials", lambda path, name: iter(trials))
    rows, sources = extractor.extract_model("quantum", tmp_path)
    assert [(int(row["n_qubits"]), int(row["tau"])) for row in rows] == [(2, 3), (3, 2)]
    assert [int(source["trial_number"]) for source in sources] == [2, 3]
    for source in sources:
        assert source["study_name"] == "quantum_mit_half_f1_multiclass_weighted"
        assert Path(source["database"]).name == f"{source['study_name']}_linear.sqlite3"


def test_classical_uses_node_specific_storage(extractor, tmp_path, monkeypatch):
    monkeypatch.setattr(extractor, "READOUTS", ("svm_scaled",))
    params = {
        "input_scaling": 0.1,
        "bias_scaling": 0.2,
        "spectral_radius": 1.2,
        "C": 1.5,
    }

    def completed(path, name):
        assert path.name == f"{name}_svm_scaled_nodes_100.sqlite3"
        yield trial(8, 0.5, "svm_scaled", params)

    monkeypatch.setattr(extractor, "completed_trials", completed)
    rows, sources = extractor.extract_model("classical", tmp_path)
    (row,) = rows
    assert int(row["nodes"]) == 100
    assert {key: float(row[key]) for key in params} == params
    assert int(sources[0]["trial_number"]) == 8


@pytest.mark.parametrize("attrs", [{}, {"n_qubits": 2}])
def test_quantum_requires_complete_qubit_groups(
    extractor, tmp_path, monkeypatch, attrs
):
    monkeypatch.setattr(extractor, "READOUTS", ("linear",))
    only = trial(1, 0.6, "linear", {"tau": 7, "beta": 1.0}, **attrs)
    monkeypatch.setattr(extractor, "completed_trials", lambda path, name: iter([only]))
    with pytest.raises(ValueError):
        extractor.extract_model("quantum", tmp_path)


def test_readout_only_csv_schema_and_metrics(extractor, tmp_path, monkeypatch):
    monkeypatch.setattr(extractor, "READOUTS", ("rf",))
    params = {"n_estimators": 250, "max_depth": 7, "min_samples_leaf": 2}
    monkeypatch.setattr(
        extractor,
        "completed_trials",
        lambda path, name: iter([trial(0, 0.6, "rf", params)]),
    )
    rows, _ = extractor.extract_model("readout", tmp_path)
    (row,) = rows
    assert list(row) == [
        "readout",
        "beta",
        "C",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "val_accuracy",
        "val_recall",
        "mean_val_f1",
        "mean_val_precision",
    ]
    assert row["readout"] == "rf"
    assert row["beta"] == row["C"] == ""
    assert {key: int(row[key]) for key in params} == params
    assert float(row["val_accuracy"]) == 0.5
    assert float(row["val_recall"]) == 0.75
    assert float(row["mean_val_f1"]) == 0.6
    assert float(row["mean_val_precision"]) == 0.625


def test_export_verifies_exact_bytes_and_never_replaces_files(
    extractor, tmp_path, monkeypatch
):
    monkeypatch.setattr(extractor, "READOUTS", ("linear",))
    sample = trial(5, 0.6, "linear", {"beta": 0.13249100037108233})
    monkeypatch.setattr(
        extractor, "completed_trials", lambda path, name: iter([sample])
    )
    dest = tmp_path / "output"
    models = ["readout"]
    with pytest.raises(FileNotFoundError):
        extractor.export(models, tmp_path, dest, verify=True)
    assert not dest.exists()
    extractor.export(models, tmp_path, dest, include_trials=True)
    csv_path = dest / "final_layer_mit_top_configs_f1.csv"
    source_path = dest / "final_layer_mit_top_configs_f1_sources.csv"
    assert csv_path.read_bytes().endswith(
        b"linear,0.132491000371082,,,,,0.5,0.75,0.6,0.625\r\n"
    )
    assert b"trial_number" in source_path.read_bytes()
    assert (dest / "final_layer_mit_top_configs_f1_trials.csv").is_file()
    before = {p: p.stat().st_mtime_ns for p in dest.iterdir()}
    extractor.export(models, tmp_path, dest, verify=True, include_trials=True)
    extractor.export(models, tmp_path, dest)
    assert before == {p: p.stat().st_mtime_ns for p in dest.iterdir()}

    csv_path.write_bytes(b"existing results")
    for verify in (True, False):
        with pytest.raises(ValueError, match="differs"):
            extractor.export(models, tmp_path, dest, verify=verify)
    assert csv_path.read_bytes() == b"existing results"


@pytest.mark.parametrize("changes", [{"mean_val_f1": 0.2}, {"mean_val_precision": ""}])
def test_bad_study_metrics_rejected(extractor, monkeypatch, tmp_path, changes):
    monkeypatch.setattr(extractor, "READOUTS", ("linear",))
    sample = trial(0, 0.8, "linear", {"beta": 0.1}, **changes)
    monkeypatch.setattr(
        extractor, "completed_trials", lambda path, name: iter([sample])
    )
    with pytest.raises(ValueError, match="trial 0"):
        extractor.extract_model("readout", tmp_path)
