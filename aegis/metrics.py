"""Defined, transparent performance calculations."""

from __future__ import annotations

import math

from .config import BatteryParameters, LoadProfile
from .simulation import SimulationResult, simulate


def theoretical_current_runtime_h(battery: BatteryParameters, current_a: float) -> float | None:
    """Ideal coulomb-counting runtime; ignores voltage and temperature limits."""
    if current_a <= 0:
        return None
    return (battery.initial_soc - battery.minimum_soc) * battery.capacity_ah / current_a


def summary_metrics(result: SimulationResult, battery: BatteryParameters, load: LoadProfile) -> dict:
    frame = result.samples
    first, last = frame.iloc[0], frame.iloc[-1]
    predicted_h = (
        None
        if result.stop_reason == "Simulation duration reached"
        else result.predicted_runtime_s / 3600.0
    )
    if load.mode == "current":
        theoretical_h = theoretical_current_runtime_h(battery, load.current_a)
    else:
        theoretical_h = None
    return {
        "predicted_runtime_h": predicted_h,
        "theoretical_current_runtime_h": theoretical_h,
        "final_soc_pct": 100.0 * float(last.soc),
        "soc_used_pct": 100.0 * (float(first.soc) - float(last.soc)),
        "minimum_voltage_v": float(frame.terminal_voltage_v.min()),
        "final_temperature_c": float(last.temperature_c),
        "maximum_temperature_c": float(frame.temperature_c.max()),
        "peak_discharge_current_a": float(frame.current_a.max()),
        "stop_reason": result.stop_reason,
        "sample_count": int(len(frame)),
    }


def thermal_reference_temperature_c(
    time_s: float,
    initial_c: float,
    ambient_c: float,
    current_a: float,
    resistance_ohm: float,
    thermal_capacity_j_k: float,
    heat_transfer_w_k: float,
) -> float:
    """Closed-form solution for constant current in the lumped thermal model."""
    if heat_transfer_w_k == 0:
        return initial_c + current_a**2 * resistance_ohm * time_s / thermal_capacity_j_k
    steady_rise = current_a**2 * resistance_ohm / heat_transfer_w_k
    tau_s = thermal_capacity_j_k / heat_transfer_w_k
    return ambient_c + steady_rise + (initial_c - ambient_c - steady_rise) * math.exp(-time_s / tau_s)
