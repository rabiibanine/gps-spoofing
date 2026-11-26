"""Step 6 check: is the dataset what we think it is?"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from gps_spoofing.config import DatasetConfig
from gps_spoofing.dataset import TYPES, load_dataset

data = load_dataset(DatasetConfig().path)
split = data["split"]

print(
    f"{'split':<7}{'runs':>6}"
    + "".join(f"{t:>11}" for t in TYPES)
    + f"{'attack steps':>15}"
)
for part, runs in split.items():
    c = Counter(r["attack_type"] for r in runs)
    pos = sum(int(r["label"].sum()) for r in runs)
    tot = sum(len(r["label"]) for r in runs)
    print(
        f"{part:<7}{len(runs):>6}"
        + "".join(f"{c[t]:>11}" for t in TYPES)
        + f"{pos / tot:>14.1%}"
    )

seeds = {part: {r["seed"] for r in runs} for part, runs in split.items()}
overlap = (
    (seeds["train"] & seeds["val"])
    | (seeds["train"] & seeds["test"])
    | (seeds["val"] & seeds["test"])
)
print(f"\nruns shared between splits: {len(overlap)}  (must be 0)")

tr = split["train"]
x_res = np.concatenate([r["x_res"] for r in tr])
x_raw = np.concatenate([r["x_raw"] for r in tr])
print("\nnormalised TRAIN features: mean ~0, std ~1")
print(
    "  residual features mean:",
    np.round(x_res.mean(axis=0), 2),
    "std:",
    np.round(x_res.std(axis=0), 2),
)
print(
    "  raw features      mean:",
    np.round(x_raw.mean(axis=0), 2),
    "std:",
    np.round(x_raw.std(axis=0), 2),
)

# one example of each attack type: residual features + the label
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
for col, typ in enumerate(["jump", "ramp", "staircase"]):
    r = next(r for r in tr if r["attack_type"] == typ)
    for row, (name, idx) in enumerate([("normalised residual r_y", 1), ("NIS", 2)]):
        ax = axes[row, col]
        ax.plot(r["t"], r["f_res"][:, idx], lw=0.5)
        ax.axvspan(r["attack_start"], r["t"][-1], color="red", alpha=0.08)
        ax.set_title(f"{typ}: {name}")
    axes[1, col].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("results/step6_examples.png", dpi=120)
