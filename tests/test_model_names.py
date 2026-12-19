"""Descriptive model names must preserve the original classes and pickle paths."""

from bioqrc import (
    classical_reservoir,
    classicalmodels,
    eqxmodels,
    qrcmodels,
    quantum_forecasting,
    quantum_reservoir,
)


def test_classical_names():
    assert classical_reservoir.ClassicalReservoirConfig is classicalmodels.RCConfig
    assert classical_reservoir.ClassicalReservoir is classicalmodels.ClassicalReservoir
    assert classical_reservoir.ProjectionLayer is classicalmodels.ProjectionLayer
    assert classical_reservoir.ReservoirLayer is classicalmodels.ReservoirLayer


def test_forecasting_names():
    assert quantum_forecasting.QuantumReservoirBase is qrcmodels.QRCBase
    assert quantum_forecasting.NumPyQuantumReservoirForecaster is qrcmodels.QRC
    assert quantum_forecasting.JAXQuantumReservoirForecaster is qrcmodels.QRCJ
    assert quantum_forecasting.JAXQuantumReservoirCrossMapper is qrcmodels.QRCCrossMap


def test_quantum_reservoir_names():
    assert quantum_reservoir.QuantumReservoirConfig is eqxmodels.QRCConfig
    assert quantum_reservoir.QuantumReservoir is eqxmodels.QuantumReservoir
    assert quantum_reservoir.SpatialQuantumReservoir is eqxmodels.SpatialQRC
    assert (
        quantum_reservoir.SpatialQuantumReservoirRegressor
        is eqxmodels.SpatialQRCRegressor
    )
    assert (
        quantum_reservoir.HamiltonianCoefficients is eqxmodels.HamiltonianCoefficients
    )
