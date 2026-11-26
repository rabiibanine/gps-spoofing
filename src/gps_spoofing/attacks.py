"""The attack: a lie added to the GPS reading. The label says when it is active."""

import numpy as np


def attack_offset(cfg, t: float) -> float:
    """How many metres the spoofer pushes the GPS reading at time t."""
    if cfg.attack_type == "none" or t < cfg.attack_start:
        return 0.0
    since = t - cfg.attack_start
    if cfg.attack_type == "jump":
        return cfg.jump_size
    if cfg.attack_type == "ramp":
        return cfg.ramp_rate * since
    if cfg.attack_type == "staircase":
        return cfg.step_size * (np.floor(since / cfg.step_interval) + 1)
    raise ValueError(f"unknown attack type: {cfg.attack_type}")


def attack_active(cfg, t: float) -> int:
    """Ground-truth label: 1 while the attack is on, else 0."""
    return int(cfg.attack_type != "none" and t >= cfg.attack_start)
