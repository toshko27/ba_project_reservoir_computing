import numpy as np

from bioqrc.utils import normalize


def test_normalize_standard_range():
    data = np.array([0, 5, 10])
    result = normalize(data, 0, 1)

    expected = np.array([0.0, 0.5, 1.0])
    assert np.allclose(result, expected)


def test_normalize_custom_bounds():
    data = np.array([10, 20, 30])
    result = normalize(data, -1, 1)

    expected = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(result, expected)


def test_normalize_constant_input():
    data = np.array([5, 5, 5])
    result = normalize(data, 0, 1)

    expected = np.array([0.5, 0.5, 0.5])
    assert np.allclose(result, expected)
