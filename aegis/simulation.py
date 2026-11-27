"""Time stepping, cut-off handling, and result packaging."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .config import BatteryParameters, LoadProfile
from .models import (
    PowerLimitError,
    current_and_power,
    current_for_load,
    derivative,
    open_circuit_voltage,
)
from .solvers import euler_step, rk4_step


@dataclass
class SimulationResult:
    samples: pd.DataFrame
    solver: str
    stop_reason: str
    predicted_runtime_s: float


def _rhs(battery: BatteryParameters, load: LoadProfile):
    return lambda t, y: derivative(t, y, battery, load)


def _measure(time_s, state, battery, load):
    soc, vp, temp = state
    current = current_for_load(time_s, soc, vp, battery, load)
    ocv = open_circuit_voltage(soc)
    voltage = ocv - current * battery.r0_ohm - vp
    return {
        "time_s": float(time_s),
        "time_h": float(time_s) / 3600.0,
        "soc": float(np.clip(soc, 0.0, 1.0)),
        "current_a": float(current),
        "ocv_v": float(ocv),
        "polarization_v": float(vp),
        "terminal_voltage_v": float(voltage),
        "temperature_c": float(temp),
        "electrical_power_w": float(current * voltage),
        "heat_generation_w": float(current * current * battery.r0_ohm),
        "heat_loss_w": float(battery.heat_transfer_w_k * (temp - battery.ambient_c)),
    }


def _next_transition(time_s: float, max_step: float, load: LoadProfile) -> float:
    """Clip integration at load discontinuities so solvers see each segment."""
    if load.mode == "step" and time_s < load.switch_after_s:
        return min(max_step, load.switch_after_s - time_s)
    if load.mode == "pulse":
        half_period = load.pulse_period_s / 2
        phase = time_s % half_period
        to_edge = half_period - phase
        # Prevent a floating point zero-length step exactly at a boundary.
        if to_edge < 1e-9:
            to_edge = half_period
        return min(max_step, to_edge)
    return max_step


def _is_load_transition(time_s: float, load: LoadProfile) -> bool:
    if load.mode == "step":
        return abs(time_s - load.switch_after_s) < 1e-8
    if load.mode == "pulse":
        half_period = load.pulse_period_s / 2
        return time_s > 0 and abs(time_s / half_period - round(time_s / half_period)) < 1e-10
    return False


def _event_fraction(old_state, new_state, old_t, new_t, battery, load):
    """Find the first linear-in-state crossing of SOC or voltage cut-off."""
    candidates: list[tuple[float, str]] = []
    if new_state[0] <= battery.minimum_soc < old_state[0]:
        den = old_state[0] - new_state[0]
        candidates.append(((old_state[0] - battery.minimum_soc) / den, "SOC limit"))

    def voltage_at(fraction):
        state = tuple(a + fraction * (b - a) for a, b in zip(old_state, new_state))
        time = old_t + fraction * (new_t - old_t)
        return _measure(time, state, battery, load)["terminal_voltage_v"]

    old_v = voltage_at(0.0)
    new_v = voltage_at(1.0)
    if new_v <= battery.voltage_cutoff_v < old_v:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if voltage_at(mid) > battery.voltage_cutoff_v:
                lo = mid
            else:
                hi = mid
        candidates.append((hi, "Voltage cutoff"))

    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])


def simulate(
    battery: BatteryParameters,
    load: LoadProfile,
    solver: str = "RK4",
    dt_s: float = 10.0,
    duration_s: float = 72_000.0,
) -> SimulationResult:
    """Run discharge until SOC, voltage, requested duration, or load limit."""
    battery.validate()
    load.validate()
    if solver not in {"Euler", "RK4"}:
        raise ValueError("Solver must be Euler or RK4.")
    if dt_s <= 0 or duration_s <= 0:
        raise ValueError("Step and simulation duration must be positive.")

    state = (battery.initial_soc, 0.0, battery.initial_temperature_c)
    time_s = 0.0
    status = "Simulation duration reached"
    try:
        rows = [_measure(time_s, state, battery, load)]
    except PowerLimitError as exc:
        # Preserve an inspectable initial state while clearly reporting that
        # the requested power cannot be served by this model at t=0.
        ocv = open_circuit_voltage(battery.initial_soc)
        rows = [{
            "time_s": 0.0,
            "time_h": 0.0,
            "soc": battery.initial_soc,
            "current_a": 0.0,
            "ocv_v": ocv,
            "polarization_v": 0.0,
            "terminal_voltage_v": ocv,
            "temperature_c": battery.initial_temperature_c,
            "electrical_power_w": 0.0,
            "heat_generation_w": 0.0,
            "heat_loss_w": battery.heat_transfer_w_k * (battery.initial_temperature_c - battery.ambient_c),
        }]
        return SimulationResult(pd.DataFrame(rows), solver, str(exc), 0.0)

    try:
        first = rows[0]
        if first["terminal_voltage_v"] <= battery.voltage_cutoff_v:
            status = "Voltage cutoff at initial condition"
        elif first["soc"] <= battery.minimum_soc:
            status = "SOC limit at initial condition"
        else:
            while time_s < duration_s:
                step_s = _next_transition(time_s, min(dt_s, duration_s - time_s), load)
                if step_s <= 1e-12:
                    break
                next_time = time_s + step_s
                transition_endpoint = _is_load_transition(next_time, load)

                def rhs(stage_time, stage_state):
                    # RK4 evaluates k4 at the segment endpoint. At a load jump,
                    # use the left-hand value for that endpoint; the next step's
                    # k1 then sees the new load. This avoids a half-step bias.
                    evaluation_time = (
                        float(np.nextafter(next_time, -np.inf))
                        if transition_endpoint and abs(stage_time - next_time) < 1e-8
                        else stage_time
                    )
                    return derivative(evaluation_time, stage_state, battery, load)

                next_state = (
                    euler_step(rhs, time_s, state, step_s)
                    if solver == "Euler"
                    else rk4_step(rhs, time_s, state, step_s)
                )
                event = _event_fraction(state, next_state, time_s, next_time, battery, load)
                if event:
                    fraction, status = event
                    time_s = time_s + fraction * step_s
                    state = tuple(a + fraction * (b - a) for a, b in zip(state, next_state))
                    if status == "SOC limit":
                        state = (battery.minimum_soc, state[1], state[2])
                    rows.append(_measure(time_s, state, battery, load))
                    break
                state = (float(np.clip(next_state[0], 0.0, 1.0)), next_state[1], next_state[2])
                time_s = next_time
                row = _measure(time_s, state, battery, load)
                if not all(isfinite(value) for value in row.values()):
                    status = "Non-finite model output"
                    break
                rows.append(row)
            else:
                status = "Simulation duration reached"
    except PowerLimitError as exc:
        status = str(exc)

    frame = pd.DataFrame(rows)
    return SimulationResult(frame, solver, status, float(frame.iloc[-1]["time_s"]))
