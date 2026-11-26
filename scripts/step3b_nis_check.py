"""Step 3b check: does the NIS behave like theory says when nothing is wrong?"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

from gps_spoofing.config import Config
from gps_spoofing.simulation import run_simulation

T95 = chi2.ppf(0.95, df=2)  # 5.991
T99 = chi2.ppf(0.99, df=2)  # 9.210


def lag1_autocorr(a):
    a = a - a.mean()
    return float((a[:-1] * a[1:]).mean() / a.var())


def nis_stats(cfg, seeds):
    nis_all, rho = [], []
    for s in seeds:
        out = run_simulation(replace(cfg, seed=s))
        nis_all.append(out["nis"])
        rho += [lag1_autocorr(out["nu_x"]), lag1_autocorr(out["nu_y"])]
    nis = np.concatenate(nis_all)
    return nis, float(np.mean(rho))


cfg = Config()
seeds = range(10)

# 1. the tuned filter, over 10 different random seeds
nis, rho = nis_stats(cfg, seeds)
print(f"thresholds from chi-square(2): 5% -> {T95:.2f}   1% -> {T99:.2f}")
print(f"\nTUNED FILTER ({len(nis)} steps, 10 seeds)")
print(f"  mean NIS            : {nis.mean():.3f}   (theory: 2.000)")
print(f"  fraction above 5.99 : {(nis > T95).mean():.3%}   (theory: 5.000%)")
print(f"  fraction above 9.21 : {(nis > T99).mean():.3%}   (theory: 1.000%)")
print(f"  lag-1 autocorrelation of residuals: {rho:+.3f}   (theory: 0)")

# 2. mistuned R: the filter ASSUMES a different GPS noise than the real one
print("\nWRONG ASSUMED GPS NOISE (real noise = 1.0 m)")
print(f"  {'assumed':>8}{'mean NIS':>11}{'above 5.99':>13}")
for assumed in [0.5, 0.75, 1.0, 1.5, 2.0]:
    n, _ = nis_stats(replace(cfg, ekf_gnss_std=assumed), range(5))
    print(f"  {assumed:>8}{n.mean():>11.3f}{(n > T95).mean():>13.2%}")

# 3. mistuned Q: scale all the process-noise values
print("\nSCALED Q (what does it change?)")
print(f"  {'Q scale':>8}{'mean NIS':>11}{'above 5.99':>13}{'EKF pos RMS (m)':>18}")
for scale in [0.1, 0.3, 1.0, 3.0, 10.0]:
    c = replace(
        cfg,
        q_pos=cfg.q_pos * scale,
        q_theta=cfg.q_theta * scale,
        q_speed=cfg.q_speed * scale,
    )
    n, _ = nis_stats(c, range(5))
    o = run_simulation(c)
    rms = np.sqrt(((o["est_x"] - o["x"]) ** 2 + (o["est_y"] - o["y"]) ** 2).mean())
    print(f"  {scale:>8}{n.mean():>11.3f}{(n > T95).mean():>13.2%}{rms:>18.3f}")

# 4. plots
out = run_simulation(cfg)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(out["t"], out["nis"], lw=0.5)
ax.axhline(T95, color="orange", ls="--", label="5% threshold (5.99)")
ax.axhline(T99, color="red", ls="--", label="1% threshold (9.21)")
ax.set_title("NIS over time (no attack)")
ax.set_xlabel("time (s)")
ax.legend()

ax = axes[1]
ax.hist(nis, bins=60, range=(0, 15), density=True, label="measured")
xs = np.linspace(0, 15, 200)
ax.plot(xs, chi2.pdf(xs, df=2), "r", label="chi-square(2) theory")
ax.set_title("Distribution of NIS")
ax.set_xlabel("NIS")
ax.legend()

ax = axes[2]
z = out["nu_x"] / np.sqrt(out["S_xx"])
ax.hist(z, bins=40, density=True, label="nu_x / sqrt(S_xx)")
xs = np.linspace(-4, 4, 200)
ax.plot(xs, np.exp(-(xs**2) / 2) / np.sqrt(2 * np.pi), "r", label="standard bell curve")
ax.set_title("Normalized residual")
ax.legend()

plt.tight_layout()
plt.savefig("results/step3b.png", dpi=120)
