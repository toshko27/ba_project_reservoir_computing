import jax.numpy as jnp

from bioqrc.metrics import rmse


def test_rmse_basic():
    times = jnp.array([0.0, 1.0, 2.0])
    func_values = jnp.array([1.0, 2.0, 3.0])
    result = rmse(times, func_values)

    expected = jnp.sqrt(jnp.sum(jnp.array([1.0, 2.0, 3.0]) ** 2) / 3)
    assert jnp.allclose(result, expected)


def test_rmse_zeros():
    times = jnp.array([0.0, 1.0, 2.0])
    func_values = jnp.array([0.0, 0.0, 0.0])
    result = rmse(times, func_values)

    expected = 0.0
    assert jnp.allclose(result, expected)


def test_rmse_single_nonzero():
    times = jnp.array([0.0, 1.0, 2.0])
    func_values = jnp.array([3.0, 0.0, 0.0])
    result = rmse(times, func_values)

    expected = jnp.sqrt(9.0 / 3)
    assert jnp.allclose(result, expected)
