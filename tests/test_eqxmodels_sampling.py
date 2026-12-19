import jax
import numpy as np

from bioqrc.eqxmodels import (
    QRCConfig,
    SpatialQRC,
    sample_qrc_coefficients,
    sample_qrc_coefficients_batch,
)

jax.config.update("jax_enable_x64", True)


def test_qrc_config_dim_returns_power_of_two():
    config = QRCConfig(
        n_qubits=5,
        input_dim=3,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=1.0,
    )

    assert config.dim == 2**config.n_qubits


def test_sample_qrc_coefficients_batch_returns_expected_length_and_shapes():
    coeffs = sample_qrc_coefficients_batch(
        n_qubits=4,
        max_energy=1.0,
        n_reservoirs=3,
        ranseed=5,
    )

    assert len(coeffs) == 3
    for coeff in coeffs:
        assert coeff.local_z.shape == (4,)
        assert coeff.pair_xx.shape == (6,)
        assert coeff.pair_yy.shape == (6,)
        assert coeff.pair_zz.shape == (6,)


def test_sample_qrc_coefficients_batch_is_deterministic():
    coeffs_a = sample_qrc_coefficients_batch(
        n_qubits=4,
        max_energy=1.0,
        n_reservoirs=3,
        ranseed=5,
    )
    coeffs_b = sample_qrc_coefficients_batch(
        n_qubits=4,
        max_energy=1.0,
        n_reservoirs=3,
        ranseed=5,
    )

    for coeff_a, coeff_b in zip(coeffs_a, coeffs_b):
        assert np.allclose(coeff_a.local_z, coeff_b.local_z)
        assert np.allclose(coeff_a.pair_xx, coeff_b.pair_xx)


def test_sample_qrc_coefficients_batch_matches_manual_seed_progression():
    coeffs = sample_qrc_coefficients_batch(
        n_qubits=4,
        max_energy=1.0,
        n_reservoirs=3,
        ranseed=5,
    )
    manual = tuple(sample_qrc_coefficients(4, 1.0, 5 + idx) for idx in range(3))

    for coeff, expected in zip(coeffs, manual):
        assert np.allclose(coeff.local_z, expected.local_z)
        assert np.allclose(coeff.pair_xx, expected.pair_xx)
        assert np.allclose(coeff.pair_yy, expected.pair_yy)
        assert np.allclose(coeff.pair_zz, expected.pair_zz)


def test_sample_qrc_coefficients_xx_zeroes_unused_pair_terms():
    coeffs = sample_qrc_coefficients(
        n_qubits=4,
        max_energy=1.0,
        ranseed=5,
    )

    assert np.allclose(coeffs.pair_yy, 0.0)
    assert np.allclose(coeffs.pair_zz, 0.0)


def test_sample_qrc_coefficients_heisenberg_reuses_pair_terms_across_axes():
    coeffs = sample_qrc_coefficients(
        n_qubits=4,
        max_energy=1.0,
        ranseed=5,
        interaction_model="heisenberg",
    )

    assert np.allclose(coeffs.pair_xx, coeffs.pair_yy)
    assert np.allclose(coeffs.pair_xx, coeffs.pair_zz)


def test_spatial_qrc_from_seed_matches_explicit_batch_coefficients():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients_batch(
        n_qubits=config.n_qubits,
        max_energy=config.max_energy,
        n_reservoirs=config.n_reservoirs,
        ranseed=7,
    )

    explicit_model = SpatialQRC(config, coeffs)
    seeded_model = SpatialQRC.from_seed(config, ranseed=7)

    assert np.allclose(
        np.asarray(explicit_model.hamiltonian),
        np.asarray(seeded_model.hamiltonian),
    )
    assert np.allclose(
        np.asarray(explicit_model.unitary_operator),
        np.asarray(seeded_model.unitary_operator),
    )


def test_spatial_qrc_init_with_ranseed_matches_explicit_batch_coefficients():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients_batch(
        n_qubits=config.n_qubits,
        max_energy=config.max_energy,
        n_reservoirs=config.n_reservoirs,
        ranseed=7,
    )

    explicit_model = SpatialQRC(config, coeffs)
    seeded_model = SpatialQRC(config, ranseed=7)

    assert np.allclose(
        np.asarray(explicit_model.hamiltonian),
        np.asarray(seeded_model.hamiltonian),
    )
    assert np.allclose(
        np.asarray(explicit_model.unitary_operator),
        np.asarray(seeded_model.unitary_operator),
    )


def test_sample_qrc_coefficients_batch_rejects_nonpositive_reservoir_count():
    try:
        sample_qrc_coefficients_batch(
            n_qubits=4,
            max_energy=1.0,
            n_reservoirs=0,
            ranseed=5,
        )
    except ValueError as exc:
        assert "n_reservoirs must be >= 1" in str(exc)
    else:
        raise AssertionError(
            "sample_qrc_coefficients_batch should reject n_reservoirs <= 0"
        )


def test_spatial_qrc_rejects_missing_and_ambiguous_constructor_inputs():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=2,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients_batch(
        n_qubits=config.n_qubits,
        max_energy=config.max_energy,
        n_reservoirs=config.n_reservoirs,
        ranseed=7,
    )

    try:
        SpatialQRC(config)
    except ValueError as exc:
        assert "Provide either coeffs_per_reservoir or ranseed" in str(exc)
    else:
        raise AssertionError("SpatialQRC should reject missing constructor inputs")

    try:
        SpatialQRC(config, coeffs, ranseed=7)
    except ValueError as exc:
        assert "Provide coeffs_per_reservoir or ranseed, not both." in str(exc)
    else:
        raise AssertionError("SpatialQRC should reject ambiguous constructor inputs")
