import jax
import jax.numpy as jnp
import numpy as np

from bioqrc.eqxmodels import (
    HamiltonianCoefficients,
    QRCConfig,
    QuantumReservoir,
    SpatialQRC,
    sample_qrc_coefficients,
)
from bioqrc.qrcmodels import QRCJ
from bioqrc.utils import convert_to_density_sequence

jax.config.update("jax_enable_x64", True)


def test_quantum_reservoir_matches_qrcj_hamiltonian_and_unitary():
    config = QRCConfig(
        n_qubits=4,
        input_dim=3,
        n_reservoirs=1,
        virtual_nodes=5,
        poly_degree=1,
        tau=1.0,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients(
        n_qubits=config.n_qubits,
        max_energy=config.max_energy,
        ranseed=42,
    )

    reservoir = QuantumReservoir(config, coeffs)
    old_model = QRCJ(
        n_qubits=config.n_qubits,
        virtual_nodes=config.virtual_nodes,
        tau=config.tau,
        max_energy=config.max_energy,
        data_dim=config.input_dim,
        ranseed=42,
    )

    assert reservoir.hamiltonian.shape == (config.dim, config.dim)
    assert reservoir.unitary_operator.shape == (config.dim, config.dim)
    assert reservoir.Zops.shape == (config.n_qubits, config.dim, config.dim)
    assert np.allclose(np.asarray(reservoir.hamiltonian), old_model.hamiltonian)
    assert np.allclose(np.asarray(reservoir.unitary_operator), old_model.Uop)


def test_spatial_qrc_construction_shapes():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = (
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 7),
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 11),
    )

    model = SpatialQRC(config, coeffs)

    assert model.hamiltonian.shape == (config.n_reservoirs, config.dim, config.dim)
    assert model.unitary_operator.shape == (
        config.n_reservoirs,
        config.dim,
        config.dim,
    )
    assert model.Zops.shape == (
        config.n_reservoirs,
        config.n_qubits,
        config.dim,
        config.dim,
    )
    assert model.last_rho.shape == (config.n_reservoirs, config.dim, config.dim)


def test_spatial_qrc_single_reservoir_matches_quantum_reservoir():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    single = QuantumReservoir(config, coeffs)
    batched = SpatialQRC(config, (coeffs,))

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    input_sequence = convert_to_density_sequence(input_series)

    next_single, single_features = single(input_sequence)
    next_batched, batched_features = batched(input_sequence)

    assert np.allclose(
        np.asarray(single.hamiltonian), np.asarray(batched.hamiltonian[0])
    )
    assert np.allclose(
        np.asarray(single.unitary_operator),
        np.asarray(batched.unitary_operator[0]),
    )
    assert np.allclose(np.asarray(single_features), np.asarray(batched_features))
    assert np.allclose(
        np.asarray(next_single.last_rho),
        np.asarray(next_batched.last_rho[0]),
    )


def test_quantum_reservoir_shifted_xx_hamiltonian_matches_manual_formula():
    config = QRCConfig(
        n_qubits=2,
        input_dim=1,
        n_reservoirs=1,
        virtual_nodes=2,
        poly_degree=1,
        tau=0.8,
        local_field_scale=0.5,
        uniform_z_field=0.4,
    )
    coeffs = HamiltonianCoefficients(
        local_z=np.array([0.2, -0.1], dtype=np.float64),
        pair_xx=np.array([1.25], dtype=np.float64),
    )

    reservoir = QuantumReservoir(config, coeffs)
    z0, z1 = np.asarray(reservoir.Zops)
    x0, x1 = np.asarray(reservoir.Xops)

    expected = (
        0.5 * (config.uniform_z_field + coeffs.local_z[0]) * z0
        + 0.5 * (config.uniform_z_field + coeffs.local_z[1]) * z1
        + coeffs.pair_xx[0] * (x0 @ x1)
    )

    assert np.allclose(np.asarray(reservoir.hamiltonian), expected)


def test_quantum_reservoir_heisenberg_hamiltonian_matches_manual_formula():
    config = QRCConfig(
        n_qubits=2,
        input_dim=1,
        n_reservoirs=1,
        virtual_nodes=2,
        poly_degree=1,
        tau=0.8,
        interaction_model="heisenberg",
        local_field_scale=0.0,
    )
    coeffs = HamiltonianCoefficients(
        local_z=np.zeros((2,), dtype=np.float64),
        pair_xx=np.array([0.7], dtype=np.float64),
        pair_yy=np.array([0.7], dtype=np.float64),
        pair_zz=np.array([0.7], dtype=np.float64),
    )

    reservoir = QuantumReservoir(config, coeffs)
    z0, z1 = np.asarray(reservoir.Zops)
    x0, x1 = np.asarray(reservoir.Xops)
    y0, y1 = np.asarray(reservoir.Yops)

    expected = coeffs.pair_xx[0] * ((x0 @ x1) + (y0 @ y1) + (z0 @ z1))

    assert np.allclose(np.asarray(reservoir.hamiltonian), expected)


def test_spatial_qrc_single_reservoir_matches_quantum_reservoir_for_heisenberg():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
        interaction_model="heisenberg",
    )
    coeffs = sample_qrc_coefficients(
        config.n_qubits,
        config.max_energy,
        7,
        interaction_model="heisenberg",
    )
    single = QuantumReservoir(config, coeffs)
    batched = SpatialQRC(config, (coeffs,))

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    input_sequence = convert_to_density_sequence(input_series)

    next_single, single_features = single(input_sequence)
    next_batched, batched_features = batched(input_sequence)

    assert np.allclose(
        np.asarray(single.hamiltonian), np.asarray(batched.hamiltonian[0])
    )
    assert np.allclose(
        np.asarray(single.unitary_operator),
        np.asarray(batched.unitary_operator[0]),
    )
    assert np.allclose(np.asarray(single_features), np.asarray(batched_features))
    assert np.allclose(
        np.asarray(next_single.last_rho),
        np.asarray(next_batched.last_rho[0]),
    )


def test_spatial_qrc_vmap_matches_python_loop_for_two_reservoirs():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = (
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 7),
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 11),
    )
    batched_model = SpatialQRC(config, coeffs)
    loop_reservoirs = tuple(QuantumReservoir(config, coeff) for coeff in coeffs)

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    input_sequence = convert_to_density_sequence(input_series)

    next_batched, batched_features = batched_model(input_sequence)

    next_loop_reservoirs = []
    loop_features = []
    for reservoir in loop_reservoirs:
        next_reservoir, features = reservoir(input_sequence)
        next_loop_reservoirs.append(next_reservoir)
        loop_features.append(features[:, :-1])

    expected_features = np.concatenate(
        [np.asarray(features) for features in loop_features],
        axis=1,
    )
    expected_features = np.concatenate(
        [
            expected_features,
            np.ones((expected_features.shape[0], 1), dtype=np.float64),
        ],
        axis=1,
    )

    assert batched_features.shape == (
        input_sequence.shape[0],
        config.n_reservoirs * config.virtual_nodes * config.n_qubits + 1,
    )
    assert np.allclose(np.asarray(batched_features), expected_features)
    assert np.allclose(np.asarray(batched_features[:, -1]), 1.0)
    assert np.allclose(
        np.asarray(next_batched.last_rho),
        np.stack(
            [np.asarray(reservoir.last_rho) for reservoir in next_loop_reservoirs]
        ),
    )


def test_spatial_qrc_updates_last_rho_and_is_reproducible():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = (
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 7),
        sample_qrc_coefficients(config.n_qubits, config.max_energy, 11),
    )
    model = SpatialQRC(config, coeffs)

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    input_sequence = convert_to_density_sequence(input_series)

    initial_rho = np.asarray(model.last_rho)
    updated_model, features = model(input_sequence)

    assert features.shape == (
        input_sequence.shape[0],
        config.n_reservoirs * config.virtual_nodes * config.n_qubits + 1,
    )
    assert np.allclose(np.asarray(features[:, -1]), 1.0)
    assert not np.allclose(np.asarray(updated_model.last_rho), initial_rho)

    rebuilt_model = SpatialQRC(config, coeffs)
    rebuilt_model, rebuilt_features = rebuilt_model(input_sequence)
    assert np.allclose(
        np.asarray(updated_model.last_rho),
        np.asarray(rebuilt_model.last_rho),
    )
    assert np.allclose(np.asarray(features), np.asarray(rebuilt_features))

    continued_model, _ = updated_model(input_sequence)
    assert not np.allclose(
        np.asarray(continued_model.last_rho),
        np.asarray(updated_model.last_rho),
    )


def test_spatial_qrc_rejects_wrong_number_of_coefficients():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients(
        n_qubits=config.n_qubits,
        max_energy=config.max_energy,
        ranseed=7,
    )

    try:
        SpatialQRC(config, (coeffs,))
    except ValueError as exc:
        assert "coeffs_per_reservoir must contain exactly 2 entries" in str(exc)
    else:
        raise AssertionError("SpatialQRC should reject mismatched coefficient counts")
