"""Step 1 check: does the car follow the route?"""

import matplotlib.pyplot as plt

from gps_spoofing.simulation import run_simulation

out = run_simulation()
route = out["route"]

print(f"steps simulated : {len(out['t'])}")
print(f"max |cross-track error| : {abs(out['cte']).max():.3f} m")
print(f"mean |cross-track error|: {abs(out['cte']).mean():.3f} m")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.plot(route[:, 0], route[:, 1], "k--", label="planned route")
ax1.plot(out["x"], out["y"], "C0", label="car (true path)")
ax1.set_xlabel("x (m)")
ax1.set_ylabel("y (m)")
ax1.legend()
ax1.set_title("Path")
ax2.plot(out["t"], out["cte"])
ax2.set_xlabel("time (s)")
ax2.set_ylabel("cross-track error (m)")
ax2.set_title("Sideways distance from the route")
ax2.grid(True)
plt.tight_layout()
plt.savefig("results/step1.png", dpi=120)
plt.show()
