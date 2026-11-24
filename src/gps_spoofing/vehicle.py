"""The bicycle model: the TRUE state of the car."""

from dataclasses import dataclass

import numpy as np


@dataclass
class VehicleState:
    x: float  # position (m)
    y: float
    theta: float  # heading (rad)
    v: float  # speed (m/s)


def step(
    state: VehicleState, steer: float, dt: float, wheelbase: float
) -> VehicleState:
    """Advance the car by one time step."""
    x = state.x + state.v * np.cos(state.theta) * dt
    y = state.y + state.v * np.sin(state.theta) * dt
    theta = state.theta + (state.v / wheelbase) * np.tan(steer) * dt
    return VehicleState(x, y, theta, state.v)
