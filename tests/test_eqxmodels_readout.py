import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bioqrc.eqxmodels import polynomial_expand_features
from bioqrc.readouts import LinearReadout

jax.config.update("jax_enable_x64", True)


def test_linear_readout_shape():
    readout = LinearReadout(feature_dim=5, output_dim=2)
    features = jnp.arange(15, dtype=jnp.float64).reshape(3, 5)

    outputs = readout(features)

    assert readout.W_out.shape == (2, 5)
    assert outputs.shape == (3, 2)
    assert np.allclose(np.asarray(outputs), 0.0)


def test_polynomial_expand_features_concatenates_feature_powers():
    features = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float64)

    expanded = polynomial_expand_features(features, degree=3)

    expected = np.array(
        [
            [1.0, 2.0, 1.0, 4.0, 1.0, 8.0],
            [3.0, 4.0, 9.0, 16.0, 27.0, 64.0],
        ]
    )
    assert expanded.shape == (2, 6)
    assert np.allclose(np.asarray(expanded), expected)


def test_polynomial_expand_features_degree_minus_one():
    features = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float64)

    expanded = polynomial_expand_features(features, degree=-1)

    expected = np.array(
        [
            [1.0, 2.0, 1.0, 2.0, 2.0, 4.0],
            [3.0, 4.0, 9.0, 12.0, 12.0, 16.0],
        ]
    )
    assert expanded.shape == (2, 6)
    assert np.allclose(np.asarray(expanded), expected)


def test_polynomial_expand_features_invalid_degree():
    features = jnp.asarray([[1.0, 2.0]], dtype=jnp.float64)

    with pytest.raises(ValueError, match="degree must be -1 or >= 1"):
        polynomial_expand_features(features, degree=0)

    with pytest.raises(ValueError, match="degree must be -1 or >= 1"):
        polynomial_expand_features(features, degree=-2)
