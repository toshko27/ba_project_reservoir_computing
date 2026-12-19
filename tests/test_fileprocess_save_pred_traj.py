import json

import numpy as np

from bioqrc.fileprocess import get_hp_hash, save_pred_traj


def test_writes_npz_and_config_with_expected_names(tmp_path):
    """Creates out_dir and writes both the .npz and config JSON with correct names."""
    pred_traj = np.array([[1.0, 2.0], [3.0, 4.0]])
    timeline = np.array([0.0, 1.0])
    hyperparams = {"lr": 1e-3, "batch_size": 64}

    out_dir = tmp_path / "results"
    prefix = "pred_traj"
    model = "qrc"
    hash_len = 8
    hp_hash = get_hp_hash(hyperparams, hash_len)

    save_pred_traj(
        pred_traj=pred_traj,
        timeline=timeline,
        hyperparams=hyperparams,
        out_dir_name=str(out_dir),
        prefix=prefix,
        model=model,
        hash_len=hash_len,
    )

    assert out_dir.is_dir()

    base = f"{prefix}_{model}_{hp_hash}"
    npz_path = out_dir / f"{base}.npz"
    cfg_path = out_dir / f"config_{base}.json"

    assert npz_path.is_file()
    assert cfg_path.is_file()


def test_npz_contains_traj_and_times_exactly(tmp_path):
    """NPZ contains keys {'traj','times'} and arrays match exactly."""
    pred_traj = np.random.randn(5, 3)
    timeline = np.linspace(0, 1, 5)
    hyperparams = {"alpha": 0.1, "beta": 2}

    out_dir = tmp_path / "out"
    hp_hash = get_hp_hash(hyperparams, 8)
    base = f"pred_traj_qrc_{hp_hash}"
    npz_path = out_dir / f"{base}.npz"

    save_pred_traj(pred_traj, timeline, hyperparams, out_dir_name=str(out_dir))

    data = np.load(npz_path)
    assert set(data.files) == {"traj", "times"}
    np.testing.assert_allclose(data["traj"], pred_traj)
    np.testing.assert_allclose(data["times"], timeline)


def test_config_json_roundtrip_and_sorted_hash_is_stable(tmp_path):
    """
    - Config JSON content equals the hyperparams dict (roundtrip)
    - Hash is stable under key order permutation (because sort_keys=True in dumps)
    """
    pred_traj = np.array([1, 2, 3])
    timeline = np.array([10, 20, 30])

    # Same content, different insertion order
    hyperparams_a = {"lr": 1e-3, "batch_size": 64, "dropout": 0.2}
    hyperparams_b = {"dropout": 0.2, "batch_size": 64, "lr": 1e-3}

    out_dir = tmp_path / "run"

    hash_len = 10
    hp_hash_a = get_hp_hash(hyperparams_a, hash_len)
    hp_hash_b = get_hp_hash(hyperparams_b, hash_len)
    assert hp_hash_a == hp_hash_b  # stability check

    save_pred_traj(
        pred_traj,
        timeline,
        hyperparams_a,
        out_dir_name=str(out_dir),
        hash_len=hash_len,
    )

    base = f"pred_traj_qrc_{hp_hash_a}"
    cfg_path = out_dir / f"config_{base}.json"

    with open(cfg_path, encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded == hyperparams_a
