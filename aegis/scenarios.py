"""Built-in reproducible operating profiles (illustrative, not measured)."""

from .config import LoadProfile


def named_load(name: str, current_a: float = 1.2, power_w: float = 4.0) -> LoadProfile:
    if name == "Constant current":
        return LoadProfile(mode="current", current_a=current_a)
    if name == "Constant power":
        return LoadProfile(mode="power", power_w=power_w)
    if name == "Step load":
        return LoadProfile(mode="step", current_a=current_a, step_current_a=1.8)
    if name == "Pulse load":
        return LoadProfile(mode="pulse", pulse_low_a=0.6, pulse_high_a=1.5)
    raise ValueError(f"Unknown scenario: {name}")
