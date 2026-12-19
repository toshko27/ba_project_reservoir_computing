import numpy as np

from bioqrc.utils import balanced_dataset


def test_balanced_dataset_filters_non_binary_labels_and_flattens_measurements():
    labels = np.array([0, 1, 2, -1])
    measurements = np.array(
        [
            [[1.0, 2.0, 99.0], [3.0, 4.0, 99.0]],
            [[5.0, 6.0, 88.0], [7.0, 8.0, 88.0]],
            [[9.0, 10.0, 77.0], [11.0, 12.0, 77.0]],
            [[13.0, 14.0, 66.0], [15.0, 16.0, 66.0]],
        ]
    )

    x_dataset, y_dataset = balanced_dataset(labels, measurements)

    expected_x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    expected_y = np.array([-1, 1])

    np.testing.assert_array_equal(x_dataset, expected_x)
    np.testing.assert_array_equal(y_dataset, expected_y)


def test_balanced_dataset_applies_current_maxsize_cutoff_per_class():
    labels = np.array([0, 0, 0, 1, 1, 1])
    measurements = np.arange(6 * 2 * 3, dtype=float).reshape(6, 2, 3)

    x_dataset, y_dataset = balanced_dataset(labels, measurements, maxsize=1)

    assert x_dataset.shape == (4, 4)
    np.testing.assert_array_equal(y_dataset, np.array([-1, -1, 1, 1]))


def test_balanced_dataset_returns_empty_arrays_when_no_binary_labels_exist():
    labels = np.array([2, 3, -1])
    measurements = np.arange(3 * 2 * 3, dtype=float).reshape(3, 2, 3)

    x_dataset, y_dataset = balanced_dataset(labels, measurements)

    assert x_dataset.shape == (0,)
    assert y_dataset.shape == (0,)
