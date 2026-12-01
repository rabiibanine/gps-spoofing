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
    ramp_rate: float = 1.0  # m/s: offset grows steadily
    step_size: float = 1.0  # m: each stair of the staircase
    step_interval: float = 3.0  # s between two stairs


@dataclass
class ExperimentConfig:
    """Settings of the EXPERIMENTS (how we compare detectors), not of the simulated world."""

    alarm_k: int = 3  # alarm after this many positive steps in a row
    target_fa: float = 0.05  # fraction of clean runs allowed to raise a false alarm
    n_calib: int = 40  # clean runs used to set the thresholds
    n_test: int = 20  # attacked runs used to measure the detectors
    calib_seed_start: int = 1000  # calibration seeds: 1000, 1001, ...
    test_seed_start: int = 0  # test seeds: 0, 1, ...
    kappa: float = 0.2  # CUSUM allowance
    ramp_rates: tuple = (0.1, 0.3, 1.0)
    n_train_seeds: int = 10  # how many times each LSTM is trained from scratch
    train_fractions: tuple = (
        0.1,
        0.25,
        0.5,
    )  # data-scarcity test: share of the training runs used
    n_scarcity_seeds: int = (
        5  # seeds per (detector, fraction) in the data-scarcity test
    )


@dataclass
class DatasetConfig:
    """How the training/validation/test runs are generated."""

    n_runs: int = 450
    seed_start: int = 5000  # dataset seeds: 5000, 5001, ... (not used elsewhere)
    frac_train: float = 0.70
    frac_val: float = 0.15  # the rest is the test set
    # probability of each run type: none, jump, ramp, staircase
    type_probs: tuple = (0.25, 0.15, 0.35, 0.25)
    # attack settings are drawn at random inside these ranges
    start_range: tuple = (30.0, 80.0)  # s
    jump_range: tuple = (5.0, 20.0)  # m
    ramp_range: tuple = (0.1, 1.0)  # m/s (drawn on a log scale)
    step_size_range: tuple = (0.5, 2.0)  # m
    step_interval_range: tuple = (2.0, 5.0)  # s
    path: str = "data/dataset.pkl"


@dataclass
class TrainConfig:
    """How an LSTM detector is trained."""

    features: str = (
        "x_res"  # "x_res" = Kalman residuals (D4), "x_raw" = raw sensors (D3)
    )
    hidden: int = 32  # size of the memory (number of slots)
    lr: float = 1e-3  # learning rate
    batch_size: int = 16  # runs processed together
    max_epochs: int = 150  # one epoch = one pass over all training runs
    patience: int = 25  # stop if validation loss doesn't improve for this many epochs
    mask_below_m: float = (
        2.0  # ignore attack steps while the lie is smaller than this (0 = off)
    )
    seed: int = 0
    model_path: str = "data/d4.pt"
