import json
import os

import pytest

import bioqrc.fileprocess as fileprocess
from bioqrc.fileprocess import get_config_data


def test_get_config_data_happy_path_reads_json(tmp_path, monkeypatch):
    # make cwd deterministic
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    # make filename deterministic
    monkeypatch.setattr(
        fileprocess, "get_hp_hash", lambda hyperparams, hash_len: "deadbeef"
    )

    relativ_path = "/runs"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    expected = {"a": 1, "b": {"c": [1, 2, 3]}, "model": "qrc"}

    file_path = runs_dir / "config_pred_traj_qrc_deadbeef.json"
    file_path.write_text(json.dumps(expected), encoding="utf-8")

    data = get_config_data(
        hyperparams={"x": 1},
        relativ_path=relativ_path,
        prefix="pred_traj",
        model="qrc",
        hash_len=8,
    )

    assert data == expected


def test_get_config_data_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    monkeypatch.setattr(
        fileprocess, "get_hp_hash", lambda hyperparams, hash_len: "deadbeef"
    )

    relativ_path = "/runs"
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)

    with pytest.raises(FileNotFoundError):
        get_config_data(
            hyperparams={"x": 1},
            relativ_path=relativ_path,
            prefix="pred_traj",
            model="qrc",
            hash_len=8,
        )
