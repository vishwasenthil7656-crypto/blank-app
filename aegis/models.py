"""Electrical and lumped-thermal model equations."""

from __future__ import annotations

from math import sqrt
from typing import Sequence

import numpy as np

from .config import BatteryParameters, LoadProfile


# Illustrative OCV-SOC table for a single-cell equivalent model. It is not
# measured data and must be replaced with a chemistry- and cell-specific curve
# before attempting to represent a real battery.
OCV_SOC = np.array([0.00, 0.10, 0.30, 0.50, 0.75, 1.00])
OCV_V = np.array([3.00, 3.30, 3.55, 3.75, 4.00, 4.20])


class PowerLimitError(ValueError):
    """Raised when requested constant power has no real operating solution."""


def open_circuit_voltage(soc: float) -> float:
    """Linear interpolation of the explicitly assumed OCV-SOC table, in volts."""
    return float(np.interp(float(np.clip(soc, 0.0, 1.0)), OCV_SOC, OCV_V))


def current_for_load(
    time_s: float,
    soc: float,
    polarization_v: float,
    battery: BatteryParameters,
    load: LoadProfile,
) -> float:
    """Return positive discharge current in amperes for the selected load."""
    if load.mode == "current":
        return load.current_a
    if load.mode == "step":
        return load.current_a if time_s < load.switch_after_s else load.step_current_a
    if load.mode == "pulse":
        phase = time_s % load.pulse_period_s
        return load.pulse_low_a if phase < load.pulse_period_s / 2 else load.pulse_high_a

    # For a constant-power load, solve P = I * (OCV - Vp - I*R0) using
    # the lower-current operating branch. This avoids using P/nominal_voltage.
    if load.power_w == 0:
        return 0.0
    source_v = open_circuit_voltage(soc) - polarization_v
    if source_v <= 0:
        raise PowerLimitError("No positive voltage remains to support the load.")
    if battery.r0_ohm == 0:
        return load.power_w / source_v
    discriminant = source_v * source_v - 4.0 * battery.r0_ohm * load.power_w
    if discriminant < 0:
        raise PowerLimitError("Requested power exceeds the model's maximum-power point.")
    return (source_v - sqrt(max(discriminant, 0.0))) / (2.0 * battery.r0_ohm)


def terminal_voltage(
    time_s: float,
    state: Sequence[float],
    battery: BatteryParameters,
    load: LoadProfile,
) -> float:
    soc, polarization_v, _temperature_c = state
    current_a = current_for_load(time_s, soc, polarization_v, battery, load)
    return open_circuit_voltage(soc) - current_a * battery.r0_ohm - polarization_v


def current_and_power(
    time_s: float,
    state: Sequence[float],
    battery: BatteryParameters,
    load: LoadProfile,
) -> tuple[float, float]:
    current_a = current_for_load(time_s, state[0], state[1], battery, load)
    voltage_v = open_circuit_voltage(state[0]) - current_a * battery.r0_ohm - state[1]
    return current_a, current_a * voltage_v


def derivative(
    time_s: float,
    state: Sequence[float],
    battery: BatteryParameters,
    load: LoadProfile,
) -> tuple[float, float, float]:
    """d[ SOC, Vp, T ]/dt; seconds, amperes, volts, kelvin/Celsius."""
    soc, polarization_v, temperature_c = state
    current_a = current_for_load(time_s, soc, polarization_v, battery, load)
    dsoc_dt = -current_a / (3600.0 * battery.capacity_ah)
    if battery.r1_ohm > 0:
        dvp_dt = (current_a * battery.r1_ohm - polarization_v) / (
            battery.r1_ohm * battery.c1_f
        )
    else:
        dvp_dt = 0.0
    # Single-node energy balance: Cth*dT/dt = I^2*R0 - hA*(T - Tamb).
    dtemp_dt = (
        current_a * current_a * battery.r0_ohm
        - battery.heat_transfer_w_k * (temperature_c - battery.ambient_c)
    ) / battery.thermal_capacity_j_k
    return dsoc_dt, dvp_dt, dtemp_dt
