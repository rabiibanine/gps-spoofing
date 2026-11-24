"""The simulation loop. For now: no noise, no attack, controller sees the truth."""

import numpy as np

from gps_spoofing.config import Config
from gps_spoofing.controller import pure_pursuit
from gps_spoofing.route import make_sine_route
from gps_spoofing.vehicle import VehicleState, step


def run_simulation(cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    route = make_sine_route(cfg)

    start = route.points[0]
    state = VehicleState(start[0], start[1], route.initial_heading(), cfg.speed)

    log = {"t": [], "x": [], "y": [], "steer": [], "cte": []}
    n_steps = int(cfg.max_duration / cfg.dt)

    for k in range(n_steps):
        # 1. the controller picks a steering angle
        #    (later it will use the Kalman ESTIMATE instead of the true state)
        steer = pure_pursuit(state.x, state.y, state.theta, state.v, route, cfg)

        # 2. the car moves
        state = step(state, steer, cfg.dt, cfg.wheelbase)

        # 3. log what happened
        log["t"].append(k * cfg.dt)
        log["x"].append(state.x)
        log["y"].append(state.y)
        log["steer"].append(steer)
        log["cte"].append(route.cross_track_error(state.x, state.y))

        if route.is_finished(state.x, state.y):
            break

    return {k: np.array(v) for k, v in log.items()} | {"route": route.points}
