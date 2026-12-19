import jax.numpy as jnp

from bioqrc.metrics import sliding_window_sum


def test_sliding_window_sum_basic():
    sequence = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = sliding_window_sum(sequence, width=3, averaged=False)

    expected = jnp.array([6.0, 9.0, 12.0, 15.0])
    assert jnp.allclose(result, expected)


def test_sliding_window_sum_averaged():
    sequence = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = sliding_window_sum(sequence, width=3, averaged=True)

    expected = jnp.array([2.0, 3.0, 4.0, 5.0])
    assert jnp.allclose(result, expected)


def test_sliding_window_sum_width_one():
    sequence = jnp.array([1.0, 2.0, 3.0, 4.0])
    result = sliding_window_sum(sequence, width=1, averaged=False)

    expected = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert jnp.allclose(result, expected)
