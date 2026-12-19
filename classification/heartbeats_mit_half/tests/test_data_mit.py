"""Regression checks for the MIT half workers using only synthetic beats."""

import pickle
import runpy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from mit import data

    return data


def test_generate_and_load_saved_splits(data, tmp_path, monkeypatch):
    from mit import paths

    source = tmp_path / "source.pkl"
    output = tmp_path / "processed" / "beats.pkl"
    monkeypatch.setattr(paths, "SOURCE_DATASET", source)
    monkeypatch.setattr(paths, "DATASET_PATH", output)

    # Importing the generator must work before the source file exists.
    generator = runpy.run_path(str(EXPERIMENT / "generate_mitdb_heartbeats.py"))
    assert not output.exists()
    from mit import generate

    monkeypatch.setattr(generate, "SOURCE_DATASET", source)
    monkeypatch.setattr(generate, "DATASET_PATH", output)

    signal = np.arange(400)
    record = {
        "record": "101",
        "signal": signal,
        "r_peaks": [89, 90, 200, 290, 291],
        "categories": [0, 1, 4, 3, 2],
    }
    other = dict(record, record="102", r_peaks=[150], categories=[0])
    source.write_bytes(pickle.dumps(([record, other], [other])))
    assert generator["main"] is generate.main
    generator["main"]()

    train, test = data.load_train_test_split(output)
    for loaded in (train, data.load_train_split(output)):
        # Both exact boundaries survive, category 4 is skipped, and category 3
        # remains in the pickle until the classification filter runs.
        np.testing.assert_array_equal(
            loaded["beats"], [signal[:200], signal[200:], signal[60:260]]
        )
        np.testing.assert_array_equal(loaded["labels"], [1, 3, 0])
        np.testing.assert_array_equal(loaded["record_numbers"], ["101", "101", "102"])
    np.testing.assert_array_equal(test["beats"], [signal[60:260]])
    np.testing.assert_array_equal(test["labels"], [0])
    np.testing.assert_array_equal(test["record_numbers"], ["102"])


@pytest.mark.parametrize("cap, indices", [(None, [0, 2, 3, 4, 6]), (1, [0, 2, 4])])
def test_build_keeps_order_groups_and_all_columns(data, cap, indices):
    beats = np.arange(28).reshape(7, 2, 2)
    labels = np.array([2, 3, 0, 2, 1, 4, 0])
    groups = np.array([110, 110, 111, 111, 111, 112, 112])
    split = {"beats": beats, "labels": labels, "record_numbers": groups}
    kwargs = {} if cap is None else {"maxsize": cap}
    x, y, records = data.build_beat_dataset(split, **kwargs)
    np.testing.assert_array_equal(x, beats[indices].reshape(len(indices), -1))
    np.testing.assert_array_equal(y, labels[indices])
    np.testing.assert_array_equal(records, groups[indices])


def test_classical_scaling_per_beat(data):
    train = np.array([[1, 3, 5], [10, 10, 10]])
    test = np.array([[300, 200, 100]])
    expected = [[-0.8, 0.0, 0.8], [-0.8, -0.8, -0.8]]
    scaled_train, scaled_test = data.scale_classical_beats(train, test)
    np.testing.assert_allclose(scaled_train, expected, atol=1e-12)
    np.testing.assert_array_equal(data.scale_classical_beats(train), scaled_train)
    np.testing.assert_allclose(scaled_test, [[0.8, 0.0, -0.8]], atol=1e-12)


def test_quantum_scaling_and_constant_beat(data):
    scaled = data.normalize_quantum_beat(np.array([1.0, 2.0, 3.0]))
    assert isinstance(scaled, jnp.ndarray)
    np.testing.assert_allclose(scaled, [0.05, 0.5, 0.95])
    np.testing.assert_array_equal(data.normalize_quantum_beat(np.ones(2)), [0.5, 0.5])


def test_training_default_caps_each_class_at_50000(data):
    labels = np.repeat([0, 1], 50_001)
    split = {
        "beats": np.zeros((len(labels), 1)),
        "labels": labels,
        "record_numbers": np.arange(len(labels)),
    }
    _, selected, groups = data.build_beat_dataset(split)
    np.testing.assert_array_equal(np.bincount(selected), [50_000, 50_000])
    np.testing.assert_array_equal(groups[[49_999, 50_000]], [49_999, 50_001])
