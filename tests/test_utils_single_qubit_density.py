import jax.numpy as jnp

from bioqrc.utils import single_qubit_density


def test_single_qubit_density_zero():
    x = 0.0
    result = single_qubit_density(x)

    expected = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
    assert jnp.allclose(result, expected)


def test_single_qubit_density_one():
    x = 1.0
    result = single_qubit_density(x)

    expected = jnp.array([[0.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    assert jnp.allclose(result, expected)


def test_single_qubit_density_half():
    x = 0.5
    result = single_qubit_density(x)

    # For x=0.5: a=0.5, c=sqrt(0.5*0.5)=0.5
    expected = jnp.array([[0.5, 0.5], [0.5, 0.5]], dtype=jnp.float64)
    assert jnp.allclose(result, expected)


def test_single_qubit_density_trace_one():
    x = 0.3
    result = single_qubit_density(x)

    # Density matrix trace should always be 1
    trace = jnp.trace(result)
    assert jnp.allclose(trace, 1.0)


def test_single_qubit_density_negative_value():
    # Negative values should be clipped to minimum (1e-32)
    x = -0.5
    result = single_qubit_density(x)
    print(result)

    # Should be treated as x ≈ 0
    expected = jnp.array([[1.0, 1.0e-16], [1.0e-16, 1e-32]], dtype=jnp.float64)
    assert jnp.allclose(result, expected, atol=1e-30)
