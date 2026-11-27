"""Validated parameter objects. SI units are used except capacity (Ah) and SOC."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryParameters:
    capacity_ah: float = 3.0
    initial_soc: float = 0.80
    minimum_soc: float = 0.05
    r0_ohm: float = 0.050
    r1_ohm: float = 0.020
    c1_f: float = 2_000.0
    voltage_cutoff_v: float = 3.00
    thermal_capacity_j_k: float = 100.0
    heat_transfer_w_k: float = 0.80
    ambient_c: float = 25.0
    initial_temperature_c: float = 25.0

    def validate(self) -> None:
        if self.capacity_ah <= 0:
            raise ValueError("Capacity must be greater than zero.")
        if not 0 <= self.minimum_soc < self.initial_soc <= 1:
            raise ValueError("SOC must satisfy 0 <= minimum < initial <= 1.")
        if self.r0_ohm < 0 or self.r1_ohm < 0:
            raise ValueError("Resistance values cannot be negative.")
        if self.r1_ohm > 0 and self.c1_f <= 0:
            raise ValueError("C1 must be positive when R1 is positive.")
        if self.voltage_cutoff_v < 0:
            raise ValueError("Voltage cutoff cannot be negative.")
        if self.thermal_capacity_j_k <= 0:
            raise ValueError("Thermal capacity must be greater than zero.")
        if self.heat_transfer_w_k < 0:
            raise ValueError("Heat transfer coefficient-area product cannot be negative.")


@dataclass(frozen=True)
class LoadProfile:
    """Discharge only. Positive current means charge leaves the battery."""

    mode: str = "current"
    current_a: float = 1.2
    power_w: float = 4.0
    step_current_a: float = 1.8
    switch_after_s: float = 1_800.0
    pulse_low_a: float = 0.6
    pulse_high_a: float = 1.5
    pulse_period_s: float = 600.0

    def validate(self) -> None:
        if self.mode not in {"current", "power", "step", "pulse"}:
            raise ValueError("Load mode must be current, power, step, or pulse.")
        values = (self.current_a, self.step_current_a, self.pulse_low_a, self.pulse_high_a)
        if any(value < 0 for value in values):
            raise ValueError("Discharge currents cannot be negative.")
        if self.power_w < 0:
            raise ValueError("Power demand cannot be negative.")
        if self.switch_after_s <= 0 or self.pulse_period_s <= 0:
            raise ValueError("Load transition times must be positive.")
