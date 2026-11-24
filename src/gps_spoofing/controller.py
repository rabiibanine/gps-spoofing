"""Pure pursuit: decides the steering angle from where the car THINKS it is."""

import numpy as np


def wrap_angle(a: float) -> float:
    """Bring an angle into [-pi, pi]."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def pure_pursuit(x, y, theta, v, route, cfg) -> float:
    lookahead = cfg.lookahead_gain * v + cfg.lookahead_min
    tx, ty = route.target_point(x, y, lookahead)
    alpha = wrap_angle(np.arctan2(ty - y, tx - x) - theta)
    steer = np.arctan2(2 * cfg.wheelbase * np.sin(alpha), lookahead)
    return float(np.clip(steer, -cfg.max_steer, cfg.max_steer))
