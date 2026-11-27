"""Physics-based teaching model for the AEGIS Battery project."""

from .config import BatteryParameters, LoadProfile
from .simulation import SimulationResult, simulate

__all__ = ["BatteryParameters", "LoadProfile", "SimulationResult", "simulate"]
