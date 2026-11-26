"""Step 2 check: do the sensors scatter around the truth with the expected spread?"""

import matplotlib.pyplot as plt

from gps_spoofing.config import Config
from gps_spoofing.simulation import run_simulation

cfg = Config()
out = run_simulation(cfg)

err_x = out["gnss_x"] - out["x"]
err_y = out["gnss_y"] - out["y"]
err_v = out["speed_meas"] - cfg.speed
err_w = out["yaw_rate_meas"] - out["yaw_rate_true"]

print(f"{'sensor':<10}{'expected std':>14}{'measured std':>14}{'mean error':>13}")
print(f"{'GNSS x':<10}{cfg.gnss_std:>14.3f}{err_x.std():>14.3f}{err_x.mean():>13.3f}")
print(f"{'GNSS y':<10}{cfg.gnss_std:>14.3f}{err_y.std():>14.3f}{err_y.mean():>13.3f}")
print(f"{'speed':<10}{cfg.speed_std:>14.3f}{err_v.std():>14.3f}{err_v.mean():>13.3f}")
print(
    f"{'yaw rate':<10}{cfg.yaw_rate_std:>14.3f}{err_w.std():>14.3f}{err_w.mean():>13.4f}"
)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ax = axes[0, 0]
n = 200  # first 20 seconds
ax.plot(out["x"][:n], out["y"][:n], "C0", label="true path")
ax.scatter(out["gnss_x"][:n], out["gnss_y"][:n], s=8, c="C1", label="GPS readings")
ax.set_title("GPS readings around the true path (first 20 s)")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.legend()
ax.axis("equal")

ax = axes[0, 1]
ax.hist(err_x, bins=40, density=True)
ax.set_title("GPS error in x (should look like a bell curve)")
ax.set_xlabel("error (m)")

ax = axes[1, 0]
ax.plot(out["t"], out["speed_meas"], lw=0.8)
ax.axhline(cfg.speed, color="k", ls="--")
ax.set_title("Measured speed (dashed = true speed)")
ax.set_xlabel("time (s)")
ax.set_ylabel("m/s")

ax = axes[1, 1]
ax.plot(out["t"], out["yaw_rate_meas"], lw=0.6, label="gyro")
ax.plot(out["t"], out["yaw_rate_true"], "k", lw=1, label="true")
ax.set_title("Yaw rate: gyro vs truth")
ax.set_xlabel("time (s)")
ax.set_ylabel("rad/s")
ax.legend()

plt.tight_layout()
plt.savefig("results/step2.png", dpi=120)
plt.show()
