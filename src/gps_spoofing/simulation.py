"""The simulation loop: noisy sensors + attack + Kalman filter."""

import numpy as np

from gps_spoofing.attacks import attack_active, attack_offset
from gps_spoofing.config import Config
from gps_spoofing.controller import pure_pursuit
from gps_spoofing.ekf import EKF
from gps_spoofing.route import make_sine_route
from gps_spoofing.sensors import measure
from gps_spoofing.vehicle import VehicleState, step


def run_simulation(cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    route = make_sine_route(cfg)

    start = route.points[0]
    state = VehicleState(start[0], start[1], route.initial_heading(), cfg.speed)
    ekf = EKF([state.x, state.y, state.theta, state.v], cfg)

    keys = [
        "t",
        "x",
        "y",
        "theta",
        "steer",
        "cte",
        "gnss_x",
        "gnss_y",
        "speed_meas",
        "yaw_rate_meas",
        "yaw_rate_true",
        "est_x",
        "est_y",
        "est_theta",
        "est_v",
        "nu_x",
        "nu_y",
        "S_xx",
        "S_yy",
        "nis",
        "attack_offset",
        "label",
    ]
    log = {k: [] for k in keys}
    n_steps = int(cfg.max_duration / cfg.dt)

    for k in range(n_steps):
        # 1. the controller picks a steering angle
        if cfg.control_from_estimate:
            cx, cy, cth, cv = ekf.x  # steer from what the car BELIEVES
        else:
            cx, cy, cth, cv = state.x, state.y, state.theta, state.v
        steer = pure_pursuit(cx, cy, cth, cv, route, cfg)

        # 2. the car moves (true state)
        state = step(state, steer, cfg.dt, cfg.wheelbase)

        # 3. the sensors read the new true state, with noise
        m = measure(state, steer, cfg, rng)

        # 4. the attacker corrupts the GPS reading (sideways to the route)
        t = k * cfg.dt
        offset = attack_offset(cfg, t)
        normal = route.left_normal(state.x, state.y)
        m.gnss_x += offset * normal[0]
        m.gnss_y += offset * normal[1]

        # 5. the Kalman filter: predict, then correct with GPS and odometer
        ekf.predict(m.yaw_rate)
        nu, S, nis = ekf.update_gnss(m.gnss_x, m.gnss_y)
        ekf.update_speed(m.speed)

        # 6. log what happened
        log["t"].append(t)
        log["x"].append(state.x)
        log["y"].append(state.y)
        log["theta"].append(state.theta)
        log["steer"].append(steer)
        log["cte"].append(route.cross_track_error(state.x, state.y))
        log["gnss_x"].append(m.gnss_x)
        log["gnss_y"].append(m.gnss_y)
        log["speed_meas"].append(m.speed)
        log["yaw_rate_meas"].append(m.yaw_rate)
        log["yaw_rate_true"].append(state.v / cfg.wheelbase * np.tan(steer))
        log["est_x"].append(ekf.x[0])
        log["est_y"].append(ekf.x[1])
        log["est_theta"].append(ekf.x[2])
        log["est_v"].append(ekf.x[3])
        log["nu_x"].append(nu[0])
        log["nu_y"].append(nu[1])
        log["S_xx"].append(S[0, 0])
        log["S_yy"].append(S[1, 1])
        log["nis"].append(nis)
        log["attack_offset"].append(offset)
        log["label"].append(attack_active(cfg, t))

        if route.is_finished(state.x, state.y):
            break

    return {k: np.array(v) for k, v in log.items()} | {"route": route.points}
