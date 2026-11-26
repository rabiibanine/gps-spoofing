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

    # --- sensors (standard deviation of the noise) ---
    gnss_std: float = 1.0  # GPS position noise (m), on x and on y
    speed_std: float = 0.1  # odometer speed noise (m/s)
    yaw_rate_std: float = 0.01  # gyroscope yaw-rate noise (rad/s)

    # --- randomness ---
    seed: int = 0  # same seed = same run, every time

    # --- Kalman filter (EKF) ---
    q_pos: float = 0.02  # process noise std on x and y (m per step)
    q_theta: float = 0.003  # process noise std on heading (rad per step)
    q_speed: float = 0.02  # process noise std on speed (m/s per step)
    control_from_estimate: bool = False  # False: steer from truth, True: from the EKF
    ekf_gnss_std: float | None = (
        None  # GPS noise the FILTER assumes (None = the true one)
    )

    # --- attack (applied to the GPS reading only) ---
    attack_type: str = "none"  # "none", "jump", "ramp" or "staircase"
    attack_start: float = 40.0  # seconds
    jump_size: float = 10.0  # m: sudden offset
    ramp_rate: float = 0.3  # m/s: offset grows steadily
    step_size: float = 1.0  # m: each stair of the staircase
    step_interval: float = 3.0  # s between two stairs
