"""Explicit Euler and classical fourth-order Runge-Kutta integrators."""

from collections.abc import Callable, Sequence

Vector = tuple[float, ...]
Rhs = Callable[[float, Sequence[float]], Sequence[float]]


def euler_step(rhs: Rhs, time_s: float, state: Vector, dt_s: float) -> Vector:
    slope = rhs(time_s, state)
    return tuple(value + dt_s * rate for value, rate in zip(state, slope))


def rk4_step(rhs: Rhs, time_s: float, state: Vector, dt_s: float) -> Vector:
    """One classical RK4 step with four derivative evaluations."""
    k1 = tuple(rhs(time_s, state))
    y2 = tuple(value + dt_s * rate / 2 for value, rate in zip(state, k1))
    k2 = tuple(rhs(time_s + dt_s / 2, y2))
    y3 = tuple(value + dt_s * rate / 2 for value, rate in zip(state, k2))
    k3 = tuple(rhs(time_s + dt_s / 2, y3))
    y4 = tuple(value + dt_s * rate for value, rate in zip(state, k3))
    k4 = tuple(rhs(time_s + dt_s, y4))
    return tuple(
        value + dt_s * (a + 2 * b + 2 * c + d) / 6
        for value, a, b, c, d in zip(state, k1, k2, k3, k4)
    )
