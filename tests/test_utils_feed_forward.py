import jax
import jax.numpy as jnp
import numpy as np

from bioqrc.utils import feed_forward_single_reservoir, single_qubit_density

jax.config.update("jax_enable_x64", True)


def test_feed_forward_output_shape():
    n_qubits = 2
    data_dim = 1
    reservoir_units = 1
    virtual_nodes = 2
    dim = 2**n_qubits
    sequence_length = 3

    Uop = np.eye(dim, dtype=complex)

    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    eye_op = np.eye(2, dtype=complex)
    Zops = np.array([np.kron(Z, eye_op), np.kron(eye_op, Z)], dtype=complex)

    rho = np.eye(dim, dtype=complex) / dim
    input_series = jnp.stack(
        [
            single_qubit_density(0.2),
            single_qubit_density(0.5),
            single_qubit_density(0.8),
        ]
    )

    last_rho, measured_signals = feed_forward_single_reservoir(
        Uop=Uop,
        Zops=Zops,
        rho=rho,
        input_series=input_series,
        data_dim=data_dim,
        reservoir_units=reservoir_units,
        virtual_nodes=virtual_nodes,
    )

    assert last_rho.shape == (dim, dim)
    assert measured_signals.shape == (sequence_length, virtual_nodes * n_qubits + 1)
    assert jnp.allclose(measured_signals[:, -1], 1.0)


def test_feed_forward_density_trace():
    n_qubits = 2
    data_dim = 1
    reservoir_units = 1
    virtual_nodes = 2
    dim = 2**n_qubits
    sequence_length = 4

    Uop = np.eye(dim, dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    eye_op = np.eye(2, dtype=complex)
    Zops = np.array([np.kron(Z, eye_op), np.kron(eye_op, Z)], dtype=complex)

    rho = np.eye(dim, dtype=complex) / dim
    input_series = jnp.stack(
        [single_qubit_density(0.3) for _ in range(sequence_length)]
    )

    last_rho, _ = feed_forward_single_reservoir(
        Uop=Uop,
        Zops=Zops,
        rho=rho,
        input_series=input_series,
        data_dim=data_dim,
        reservoir_units=reservoir_units,
        virtual_nodes=virtual_nodes,
    )

    trace = jnp.trace(last_rho)
    assert jnp.allclose(trace, 1.0)
