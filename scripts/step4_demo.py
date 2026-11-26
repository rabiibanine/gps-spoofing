"""Step 4 check: does the attack really push the car off its route?"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from gps_spoofing.config import Config
from gps_spoofing.route import Route
from gps_spoofing.simulation import run_simulation

base = Config(control_from_estimate=True)  # the car now steers from the Kalman estimate
types = ["none", "jump", "ramp", "staircase"]
runs = {typ: run_simulation(replace(base, attack_type=typ)) for typ in types}
route = Route(runs["none"]["route"])

print(
    f"{'attack':<11}{'GPS offset at end':>19}{'true error at end':>19}{'max |true error|':>18}{'car believes at end':>21}"
)
for typ, o in runs.items():
    believed = route.cross_track_error(o["est_x"][-1], o["est_y"][-1])
    print(
        f"{typ:<11}{o['attack_offset'][-1]:>17.1f} m{o['cte'][-1]:>17.1f} m"
        f"{abs(o['cte']).max():>16.1f} m{believed:>19.1f} m"
    )


# A simple detector, just to preview what is coming: alarm after 3 NIS values in a row above 9.21
def first_alarm(nis, thr=9.21, k=3, start=0):
    run = 0
    for i, v in enumerate(nis):
        if i < start:
            continue
        run = run + 1 if v > thr else 0
        if run >= k:
            return i
    return None


print("\nPREVIEW: 'alarm after 3 NIS values above 9.21 in a row' (10 random seeds)")
start_idx = int(base.attack_start / base.dt)
for typ in types:
    delays, devs, hits = [], [], 0
    for seed in range(10):
        o = run_simulation(replace(base, attack_type=typ, seed=seed))
        i = first_alarm(o["nis"], start=0 if typ == "none" else start_idx)
        if i is not None:
            hits += 1
            delays.append(o["t"][i] - base.attack_start)
            devs.append(abs(o["cte"][i]))
    if typ == "none":
        print(f"  {typ:<10} false alarms in {hits}/10 clean runs")
    elif hits:
        print(
            f"  {typ:<10} detected {hits}/10, delay {np.mean(delays):5.1f} s, "
            f"car already {np.mean(devs):5.1f} m off the route"
        )
    else:
        print(f"  {typ:<10} never detected")

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
o = runs["ramp"]
ax = axes[0, 0]
ax.plot(o["route"][:, 0], o["route"][:, 1], "k--", label="planned route")
ax.plot(o["x"], o["y"], "C3", label="TRUE path (ramp attack)")
ax.plot(o["est_x"], o["est_y"], "C0", lw=1, label="where the car BELIEVES it is")
ax.set_title("Ramp attack: the car believes it is on the route")
ax.legend()
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")

ax = axes[0, 1]
for typ in types:
    ax.plot(runs[typ]["t"], runs[typ]["cte"], label=typ)
ax.axvline(base.attack_start, color="gray", ls=":")
ax.set_title("TRUE distance from the route")
ax.set_xlabel("time (s)")
ax.set_ylabel("m")
ax.legend()

ax = axes[1, 0]
for typ in ["jump", "ramp", "staircase"]:
    ax.plot(runs[typ]["t"], runs[typ]["attack_offset"], label=typ)
ax.set_title("What the attacker adds to the GPS reading")
ax.set_xlabel("time (s)")
ax.set_ylabel("m")
ax.legend()

ax = axes[1, 1]
ax.plot(o["t"], o["nis"], lw=0.6)
ax.axhline(9.21, color="red", ls="--", label="1% threshold (9.21)")
ax.axvline(base.attack_start, color="gray", ls=":", label="attack starts")
ax.set_title("NIS during the ramp attack")
ax.set_xlabel("time (s)")
ax.legend()

plt.tight_layout()
plt.savefig("results/step4.png", dpi=120)
