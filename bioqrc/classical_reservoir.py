"""Descriptive imports for the classical reservoir model and its layers."""

from .classicalmodels import (
    ClassicalReservoir,
    ProjectionLayer,
    ReservoirLayer,
)
from .classicalmodels import RCConfig as ClassicalReservoirConfig

__all__ = [
    "ClassicalReservoir",
    "ClassicalReservoirConfig",
    "ProjectionLayer",
    "ReservoirLayer",
]
