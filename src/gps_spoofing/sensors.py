"""The car's sensors: they see the true state through noise."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Measurements:
    gnss_x: float  # GPS position (m)
    gnss_y: float
    speed: float  # odometer speed (m/s)
    yaw_rate: float  # gyroscope turning rate (rad/s)


def measure(state, steer: float, cfg, rng: np.random.Generator) -> Measurements:
    """Turn the true state into noisy sensor readings."""
    true_yaw_rate = state.v / cfg.wheelbase * np.tan(steer)
    return Measurements(
        gnss_x=state.x + rng.normal(0.0, cfg.gnss_std),
        gnss_y=state.y + rng.normal(0.0, cfg.gnss_std),
        speed=state.v + rng.normal(0.0, cfg.speed_std),
        yaw_rate=true_yaw_rate + rng.normal(0.0, cfg.yaw_rate_std),
    )
