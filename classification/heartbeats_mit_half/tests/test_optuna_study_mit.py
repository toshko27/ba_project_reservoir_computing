"""Compatibility checks for the MIT Optuna workers using temporary storage."""

import argparse
import importlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1]


@pytest.fixture
def common(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from mit.optimization import common

    return common


@pytest.fixture
def args(common, tmp_path):
    parser = argparse.ArgumentParser()
    common.add_study_arguments(parser, "example")
    return parser.parse_args(["--output-root", str(tmp_path), "--readout", "rf"])


@pytest.mark.parametrize(
    "model, name, size_arg, default",
    [
        ("classical", "classical_mit_half_f1_multiclass_weighted", "nodes", 100),
        ("quantum", "quantum_mit_half_f1_multiclass_weighted", "n_qubits", None),
        ("readout", "final_layer_mit_f1_multiclass_weighted", "split_seed", 42),
    ],
)
def test_worker_defaults(monkeypatch, model, name, size_arg, default):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    monkeypatch.setattr(sys, "argv", ["worker"])
    # Worker modules set their JAX environment on import.
    with patch.dict(os.environ):
        worker = importlib.import_module(f"mit.optimization.{model}")
        args = worker.parse_args()
    assert args.study_name == name
    assert getattr(args, size_arg) == default
    assert args.output_root == EXPERIMENT / "studies"
    assert (args.readout, args.n_trials, args.seed) == ("linear", 50, 42)
    assert args.storage is None and args.timeout is None
    assert not args.resume_existing_db and not args.overwrite_existing_db


def test_resume_and_overwrite_are_mutually_exclusive(common):
    parser = argparse.ArgumentParser()
    common.add_study_arguments(parser, "example")
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--resume-existing-db", "--overwrite-existing-db"])
    assert error.value.code == 2


def test_classical_storage_and_config(common, args, tmp_path):
    args.nodes = 300
    config = {"input_dim": 1, "connection_prob": 0.1}
    folder, path, url, db = common.prepare_sqlite_storage(args, config)
    assert folder == tmp_path / "example"
    assert path == folder / "base_config.json"
    assert json.loads(path.read_text()) == config
    assert db == folder / "example_rf_nodes_300.sqlite3"
    assert url == f"sqlite:///{db}"


def test_quantum_sizes_share_database(common, args):
    args.n_qubits = 2
    folder, _, _, db = common.prepare_sqlite_storage(args, {"virtual_nodes": 1})
    assert db == folder / "example_rf.sqlite3"
    args.n_qubits = 5
    assert common.prepare_sqlite_storage(args, {"virtual_nodes": 1})[3] == db


def test_rejected_relative_storage_leaves_config_intact(
    common, args, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    args.storage = "sqlite:///local.sqlite3"
    _, config, _, db = common.prepare_sqlite_storage(args, {"input_dim": 1})
    assert db.resolve() == tmp_path / "local.sqlite3"
    db.touch()
    with pytest.raises(FileExistsError):
        common.prepare_sqlite_storage(args, {"input_dim": 2})
    assert json.loads(config.read_text()) == {"input_dim": 1}


def test_readout_existing_db_requires_explicit_resume(common, args):
    folder, path, _, db = common.prepare_sqlite_storage(args)
    assert path is None and not (folder / "base_config.json").exists()
    assert db == folder / "example_rf.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE history AS SELECT 42 AS seed")
        conn.commit()
    original = db.read_bytes()
    with pytest.raises(FileExistsError):
        common.prepare_sqlite_storage(args)
    args.resume_existing_db = True
    assert common.prepare_sqlite_storage(args)[3] == db
    assert db.read_bytes() == original


def test_explicit_overwrite_removes_only_selected_db_and_sidecars(
    common, args, tmp_path
):
    db = tmp_path / "custom.sqlite3"
    files = [db, *(tmp_path / f"custom.sqlite3-{s}" for s in ("shm", "wal", "journal"))]
    other = tmp_path / "other.sqlite3"
    for path in [*files, other]:
        path.touch()
    args.storage = f"sqlite:///{db}"
    args.overwrite_existing_db = True
    _, _, url, selected = common.prepare_sqlite_storage(args)
    assert url == args.storage and selected == db
    assert all(not path.exists() for path in files)
    assert other.exists()


def test_trial_schema_and_objective(common):
    trial = optuna.trial.FixedTrial({}, number=7)
    scores = np.arange(16).reshape(8, 2) / 16
    objective = common.record_trial_metrics(trial, "svm_scaled", *scores)
    assert isinstance(objective, float)
    assert objective == 4.5 / 16
    assert trial.user_attrs == {
        "readout": "svm_scaled",
        "mean_train_accuracy": 2.5 / 16,
        "mean_val_f1": 4.5 / 16,
        "mean_train_f1": 6.5 / 16,
        "mean_train_recall": 10.5 / 16,
        "mean_val_precision": 12.5 / 16,
        "mean_train_precision": 14.5 / 16,
        "val_accuracy_folds": scores[0].tolist(),
        "train_accuracy_folds": scores[1].tolist(),
        "val_f1_folds": scores[2].tolist(),
        "val_recall_folds": scores[4].tolist(),
        "train_recall_folds": scores[5].tolist(),
        "val_precision_folds": scores[6].tolist(),
    }


@pytest.mark.parametrize("target", [":memory:", "file:example.db?uri=true"])
def test_overwrite_requires_a_file(common, args, target):
    args.storage = f"sqlite:///{target}"
    args.overwrite_existing_db = True
    with pytest.raises(ValueError, match="plain SQLite file"):
        common.prepare_sqlite_storage(args)


def test_run_and_resume_seeded_study(common, args, tmp_path, monkeypatch):
    source = tmp_path / "synthetic.pkl"
    source.touch()
    monkeypatch.setattr(common, "DATASET_PATH", source)
    monkeypatch.setattr(common, "load_train_split", lambda path: {"source": path})
    args.n_trials = 1

    def build_objective(train_split, seed, readout_name, n_qubits):
        assert train_split == {"source": source}
        assert (seed, readout_name, n_qubits) == (42, "rf", 3)
        return lambda trial: trial.suggest_float("score", 0.0, 1.0)

    common.run_study(args, build_objective, n_qubits=3)
    args.resume_existing_db = True
    common.run_study(args, build_objective, n_qubits=3)
    db = tmp_path / "example" / "example_rf.sqlite3"
    study = optuna.load_study(study_name="example", storage=f"sqlite:///{db}")
    assert study.direction == optuna.study.StudyDirection.MAXIMIZE
    assert len(study.trials) == 2
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
