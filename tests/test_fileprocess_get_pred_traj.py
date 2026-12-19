import os

import numpy as np
import pytest

import bioqrc.fileprocess as fileprocess
from bioqrc.fileprocess import get_pred_traj


def test_get_pred_traj_happy_path_reads_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    monkeypatch.setattr(
        fileprocess, "get_hp_hash", lambda hyperparams, hash_len: "deadbeef"
    )

    relativ_path = "/runs"  # because function does cwd + relativ_path
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    expected_pred = np.arange(6).reshape(2, 3)
    expected_times = np.array([0.0, 0.1, 0.2])

    file_path = runs_dir / "pred_traj_qrc_deadbeef.npz"
    np.savez(file_path, traj=expected_pred, times=expected_times)

    pred, timeline = get_pred_traj(
        hyperparams={"any": "thing"},
        relativ_path=relativ_path,
        prefix="pred_traj",
        model="qrc",
        hash_len=8,
    )

    np.testing.assert_array_equal(pred, expected_pred)
    np.testing.assert_array_equal(timeline, expected_times)


def test_get_pred_traj_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    monkeypatch.setattr(
        fileprocess, "get_hp_hash", lambda hyperparams, hash_len: "deadbeef"
    )

    relativ_path = "/runs"
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)

    with pytest.raises(FileNotFoundError):
        get_pred_traj(
            hyperparams={"x": 1},
            relativ_path=relativ_path,
            prefix="pred_traj",
            model="qrc",
            hash_len=8,
        )


def test_get_pred_traj_missing_keys_raises_keyerror(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    monkeypatch.setattr(
        fileprocess, "get_hp_hash", lambda hyperparams, hash_len: "deadbeef"
    )

    relativ_path = "/runs"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    file_path = runs_dir / "pred_traj_qrc_deadbeef.npz"
    np.savez(file_path, wrong_key=np.array([1, 2, 3]))

    with pytest.raises(KeyError):
        get_pred_traj(
            hyperparams={"x": 1},
            relativ_path=relativ_path,
            prefix="pred_traj",
            model="qrc",
            hash_len=8,
        )
