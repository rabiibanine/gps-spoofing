"""Step 3a check: does the Kalman filter beat the raw GPS?"""

import matplotlib.pyplot as plt
import numpy as np

from gps_spoofing.config import Config
from gps_spoofing.simulation import run_simulation

cfg = Config()
out = run_simulation(cfg)

raw_err = np.hypot(out["gnss_x"] - out["x"], out["gnss_y"] - out["y"])
ekf_err = np.hypot(out["est_x"] - out["x"], out["est_y"] - out["y"])
head_err = np.degrees(out["est_theta"] - out["theta"])
speed_err = out["est_v"] - cfg.speed

print(f"raw GPS position error : RMS {np.sqrt((raw_err**2).mean()):.3f} m")
print(f"EKF position error     : RMS {np.sqrt((ekf_err**2).mean()):.3f} m")
print(f"EKF heading error      : RMS {np.sqrt((head_err**2).mean()):.3f} deg")
print(f"EKF speed error        : RMS {np.sqrt((speed_err**2).mean()):.3f} m/s")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ax = axes[0, 0]
n = 200
ax.plot(out["x"][:n], out["y"][:n], "k", label="true path")
ax.scatter(out["gnss_x"][:n], out["gnss_y"][:n], s=8, c="C1", label="raw GPS")
ax.plot(out["est_x"][:n], out["est_y"][:n], "C0", label="EKF estimate")
ax.set_title("First 20 s: true path, raw GPS, EKF")
ax.legend()
ax.axis("equal")

ax = axes[0, 1]
ax.plot(out["t"], raw_err, lw=0.5, c="C1", label="raw GPS")
ax.plot(out["t"], ekf_err, lw=1, c="C0", label="EKF")
ax.set_title("Position error over time (m)")
ax.set_xlabel("time (s)")
ax.legend()

ax = axes[1, 0]
ax.plot(out["t"], head_err)
ax.set_title("EKF heading error (degrees)")
ax.set_xlabel("time (s)")

ax = axes[1, 1]
ax.plot(out["t"], out["speed_meas"], lw=0.5, c="C1", label="odometer")
ax.plot(out["t"], out["est_v"], c="C0", label="EKF speed")
ax.axhline(cfg.speed, color="k", ls="--")
ax.set_title("Speed: raw vs estimate")
ax.set_xlabel("time (s)")
ax.legend()

plt.tight_layout()
plt.savefig("results/step3.png", dpi=120)
