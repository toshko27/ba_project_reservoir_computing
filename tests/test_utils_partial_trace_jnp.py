import jax.numpy as jnp

from bioqrc.utils import partial_trace_jnp


def test_partial_trace_jnp_keep_first():
    # 2-qubit system, keep first qubit
    rho = jnp.array(
        [
            [0.5, 0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.5],
        ],
        dtype=jnp.complex64,
    )
    print(partial_trace_jnp(rho, keep=[0], dims=[2, 2]))
    result = partial_trace_jnp(rho, keep=[0], dims=[2, 2])

    # Trace out second qubit, keep first
    expected = jnp.array(
        [[0.5 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.5 + 0.0j]], dtype=jnp.complex64
    )
    assert jnp.allclose(result, expected)


def test_partial_trace_jnp_keep_second():
    # 2-qubit system, keep second qubit
    rho = jnp.array(
        [
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.complex64,
    )

    result = partial_trace_jnp(rho, keep=[1], dims=[2, 2])

    # Trace out first qubit, keep second
    expected = jnp.array([[0.5, 0.0], [0.0, 0.5]], dtype=jnp.complex64)
    assert jnp.allclose(result, expected)


def test_partial_trace_jnp_three_qubit():
    # 3-qubit system, keep only first qubit
    dim = 2**3
    rho = jnp.eye(dim, dtype=jnp.complex64) / dim

    result = partial_trace_jnp(rho, keep=[0], dims=[2, 2, 2])

    # Should be maximally mixed state for single qubit
    expected = jnp.eye(2, dtype=jnp.complex64) / 2
    assert jnp.allclose(result, expected)
