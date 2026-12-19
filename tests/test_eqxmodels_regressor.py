import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from sklearn.exceptions import NotFittedError

from bioqrc.eqxmodels import (
    QRCConfig,
    SpatialQRC,
    SpatialQRCRegressor,
    polynomial_expand_features,
    sample_qrc_coefficients,
)
from bioqrc.qrcmodels import QRCJ
from bioqrc.utils import convert_to_density_sequence, ridge_closed_form

jax.config.update("jax_enable_x64", True)


def test_spatial_qrc_regressor_train_matches_direct_features_and_ridge():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=2,
        tau=0.8,
        max_energy=1.0,
        beta=1e-3,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    reservoir = SpatialQRC(config, (coeffs,))
    regressor = SpatialQRCRegressor(reservoir)

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    input_density = convert_to_density_sequence(input_series)
    targets = jnp.asarray(
        [[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]],
        dtype=jnp.float64,
    )

    direct_reservoir = eqx.tree_at(
        lambda model: model.last_rho,
        reservoir,
        reservoir.first_rho,
    )
    direct_reservoir, expected_features = direct_reservoir(input_density)
    expected_features = polynomial_expand_features(
        expected_features, config.poly_degree
    )
    expected_weights = ridge_closed_form(expected_features, targets, config.beta)

    trained_model, features = regressor.train(
        input_density,
        targets,
        input_is_density=True,
    )

    assert trained_model.trained is True
    assert trained_model.output_dim == config.input_dim
    assert np.allclose(np.asarray(features), np.asarray(expected_features))
    assert np.allclose(
        np.asarray(trained_model.readout.W_out),
        np.asarray(expected_weights),
    )
    assert np.allclose(
        np.asarray(trained_model.reservoir.last_rho),
        np.asarray(direct_reservoir.last_rho),
    )


def test_spatial_qrc_regressor_train_accepts_coordinate_inputs():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=2,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    regressor = SpatialQRCRegressor(SpatialQRC(config, (coeffs,)))
    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    targets = jnp.asarray(
        [[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]],
        dtype=jnp.float64,
    )

    trained_model, features = regressor.train(
        input_series,
        targets,
        input_is_density=False,
    )

    assert trained_model.trained is True
    assert features.shape == (
        input_series.shape[0],
        (config.n_reservoirs * config.virtual_nodes * config.n_qubits + 1)
        * config.poly_degree,
    )


def test_spatial_qrc_regressor_predict_requires_training():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    regressor = SpatialQRCRegressor(SpatialQRC(config, (coeffs,)))

    try:
        regressor.predict(jnp.asarray([0.1, 0.2], dtype=jnp.float64), steps=3)
    except NotFittedError:
        pass
    else:
        raise AssertionError("Predict should require a trained readout")


def test_spatial_qrc_regressor_predict_is_deterministic_and_updates_state():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=2,
        tau=0.8,
        max_energy=1.0,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    regressor = SpatialQRCRegressor(SpatialQRC(config, (coeffs,)))
    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    targets = jnp.asarray(
        [[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]],
        dtype=jnp.float64,
    )
    trained_model, _ = regressor.train(input_series, targets, input_is_density=False)

    init_input = jnp.asarray([0.2, 0.3], dtype=jnp.float64)
    updated_model, predictions = trained_model.predict(init_input, steps=4)
    rebuilt_model, rebuilt_predictions = trained_model.predict(init_input, steps=4)

    assert predictions.shape == (4, 2)
    assert np.allclose(np.asarray(predictions), np.asarray(rebuilt_predictions))
    assert not np.allclose(
        np.asarray(updated_model.reservoir.last_rho),
        np.asarray(trained_model.reservoir.last_rho),
    )


def test_spatial_qrc_regressor_predict_with_zero_weights_returns_zero_outputs():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
    )
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, 7)
    reservoir = SpatialQRC(config, (coeffs,))
    regressor = SpatialQRCRegressor(reservoir)
    trained_regressor = eqx.tree_at(
        lambda model: (model.trained, model.readout.W_out),
        regressor,
        (True, jnp.zeros_like(regressor.readout.W_out)),
    )

    updated_model, predictions = trained_regressor.predict(
        jnp.asarray([0.1, 0.2], dtype=jnp.float64),
        steps=3,
    )

    assert predictions.shape == (3, 2)
    assert np.allclose(np.asarray(predictions), 0.0)
    assert not np.allclose(
        np.asarray(updated_model.reservoir.last_rho),
        np.asarray(trained_regressor.reservoir.last_rho),
    )


def test_spatial_qrc_regressor_predict_matches_qrcj_for_degree_one():
    config = QRCConfig(
        n_qubits=3,
        input_dim=2,
        n_reservoirs=1,
        virtual_nodes=4,
        poly_degree=1,
        tau=0.8,
        max_energy=1.0,
        beta=1e-6,
    )
    seed = 7
    coeffs = sample_qrc_coefficients(config.n_qubits, config.max_energy, seed)
    regressor = SpatialQRCRegressor(SpatialQRC(config, (coeffs,)))
    qrcj = QRCJ(
        n_qubits=config.n_qubits,
        virtual_nodes=config.virtual_nodes,
        tau=config.tau,
        max_energy=config.max_energy,
        data_dim=config.input_dim,
        ranseed=seed,
        beta=config.beta,
    )

    input_series = jnp.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        dtype=jnp.float64,
    )
    targets = jnp.asarray(
        [[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]],
        dtype=jnp.float64,
    )
    input_density = convert_to_density_sequence(input_series)

    trained_regressor, _ = regressor.train(
        input_density,
        targets,
        input_is_density=True,
    )
    qrcj.train(input_density, targets)

    init_input = jnp.asarray([0.2, 0.3], dtype=jnp.float64)
    updated_regressor, regressor_predictions = trained_regressor.predict(
        init_input,
        steps=4,
    )
    qrcj_predictions = qrcj.predict(init_input[None, :], steps=4)

    assert np.allclose(
        np.asarray(trained_regressor.readout.W_out),
        np.asarray(qrcj.W_out),
    )
    assert np.allclose(
        np.asarray(regressor_predictions),
        np.asarray(qrcj_predictions[:, 0, :]),
    )
    assert np.allclose(
        np.asarray(updated_regressor.reservoir.last_rho[0]),
        np.asarray(qrcj.last_rho),
    )
