"""All the numbers of the simulation in one place."""

from dataclasses import dataclass


@dataclass
class Config:
    # --- time ---
    dt: float = 0.1  # seconds per simulation step
    max_duration: float = 150  # safety limit (seconds)

    # --- vehicle ---
    speed: float = 10.0  # m/s (kept constant)
    wheelbase: float = 2.7  # L, distance between the axles (m)
    max_steer: float = 0.5  # steering angle limit (rad, about 28 degrees)

    # --- controller (pure pursuit) ---
    lookahead_gain: float = 0.5  # Ld = lookahead_gain * speed + lookahead_min
    lookahead_min: float = 2.0  # metres

    # --- route (a gentle sine wave) ---
    route_length: float = 1300.0  # metres along x
    route_amplitude: float = 25.0  # metres
    route_wavelength: float = 400.0
    route_spacing: float = 1.0  # distance between route points (m)
