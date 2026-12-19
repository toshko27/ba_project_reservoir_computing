"""Quantum reservoir forecasters and cross mapping from qrcmodels."""

from .qrcmodels import QRC as NumPyQuantumReservoirForecaster
from .qrcmodels import QRCJ as JAXQuantumReservoirForecaster
from .qrcmodels import QRCBase as QuantumReservoirBase
from .qrcmodels import QRCCrossMap as JAXQuantumReservoirCrossMapper

__all__ = [
    "QuantumReservoirBase",
    "NumPyQuantumReservoirForecaster",
    "JAXQuantumReservoirForecaster",
    "JAXQuantumReservoirCrossMapper",
]
