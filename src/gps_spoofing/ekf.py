"""Extended Kalman filter. State: [x, y, theta, v]."""

import numpy as np


class EKF:
    def __init__(self, x0, cfg):
        self.dt = cfg.dt
        # GPS noise the filter ASSUMES (may differ from the true one, see step 3b)
        r_std = cfg.ekf_gnss_std if cfg.ekf_gnss_std is not None else cfg.gnss_std
        self.x = np.array(x0, dtype=float)  # state estimate
        self.P = np.diag(
            [
                r_std**2,
                r_std**2,  # uncertainty
                0.05**2,
                0.1**2,
            ]
        )
        self.Q = np.diag(
            [
                cfg.q_pos**2,
                cfg.q_pos**2,  # model noise
                cfg.q_theta**2,
                cfg.q_speed**2,
            ]
        )
        self.R_gnss = r_std**2 * np.eye(2)  # GPS noise
        self.R_speed = cfg.speed_std**2  # odometer noise
        self.H_gnss = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def predict(self, yaw_rate: float) -> None:
        """Move the estimate forward using the motion model."""
        x, y, th, v = self.x
        dt = self.dt
        self.x = np.array(
            [x + v * np.cos(th) * dt, y + v * np.sin(th) * dt, th + yaw_rate * dt, v]
        )
        F = np.array(
            [
                [1, 0, -v * dt * np.sin(th), dt * np.cos(th)],
                [0, 1, v * dt * np.cos(th), dt * np.sin(th)],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        self.P = F @ self.P @ F.T + self.Q

    def update_gnss(self, zx: float, zy: float):
        """Correct with the GPS reading. Returns innovation, its covariance, NIS."""
        H = self.H_gnss
        z = np.array([zx, zy])
        nu = z - H @ self.x  # innovation (the surprise)
        S = H @ self.P @ H.T + self.R_gnss  # expected size of the surprise
        K = self.P @ H.T @ np.linalg.inv(S)  # gain
        self.x = self.x + K @ nu
        self.P = (np.eye(4) - K @ H) @ self.P
        self.P = (self.P + self.P.T) / 2  # keep P symmetric
        nis = float(nu @ np.linalg.solve(S, nu))
        return nu, S, nis

    def update_speed(self, v_meas: float) -> None:
        """Correct with the odometer reading."""
        nu = v_meas - self.x[3]
        S = self.P[3, 3] + self.R_speed
        K = self.P[:, 3] / S
        self.x = self.x + K * nu
        self.P = self.P - np.outer(K, self.P[3, :])
        self.P = (self.P + self.P.T) / 2
