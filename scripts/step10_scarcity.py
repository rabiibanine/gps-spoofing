"""Step 10: hypothesis A, second half. Does D4 (residuals) degrade less than D3 (raw)
when there is little training data?"""

import contextlib
import io
import json
import os
import sys
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from gps_spoofing.config import DatasetConfig, ExperimentConfig, TrainConfig
from gps_spoofing.dataset import TYPES, load_dataset, make_record
from gps_spoofing.metrics import calibrate_threshold, evaluate_records, run_statistic
from gps_spoofing.train import predict_logits, train_model

FULL_D4, FULL_D3 = "results/step8_d4_seeds.json", "results/step9_d3_seeds.json"
SAVE = "results/step10_scarcity.json"
for f in (FULL_D4, FULL_D3):
    if not os.path.exists(f):
        sys.exit(f"{f} not found: run steps 8 and 9 first")

exp = ExperimentConfig()
data = load_dataset(DatasetConfig().path)
split, norms, base = data["split"], data["norms"], data["base_config"]

calib = []
for s in range(100):
    rec = make_record(replace(base, attack_type="none", seed=8000 + s))
    rec["x_res"] = (rec["f_res"] - norms["res"][0]) / norms["res"][1]
    rec["x_raw"] = (rec["f_raw"] - norms["raw"][0]) / norms["raw"][1]
    calib.append(rec)
test = split["test"]
test_clean = [r for r in test if r["attack_type"] == "none"]


def report(score_fn) -> dict:
    thr = calibrate_threshold([score_fn(r) for r in calib], exp.target_fa, exp.alarm_k)
    out = {}
    for typ in TYPES[1:]:
        runs = [r for r in test if r["attack_type"] == typ]
        out[typ] = evaluate_records(
            runs, [score_fn(r) for r in runs], thr, base.dt, exp.alarm_k
        )
    out["false_alarm_rate"] = float(
        np.mean([run_statistic(score_fn(r), exp.alarm_k) > thr for r in test_clean])
    )
    return out


def subsample(fraction: float, seed: int) -> dict:
    """A random share of the training runs, taken separately inside each attack type."""
    rng = np.random.default_rng(seed)
    train = []
    for typ in TYPES:
        group = [r for r in split["train"] if r["attack_type"] == typ]
        n = max(2, int(round(fraction * len(group))))
        train += [group[i] for i in rng.permutation(len(group))[:n]]
    return {**split, "train": train}


results = json.load(open(SAVE)) if os.path.exists(SAVE) else {}
if results:
    print(f"resuming: {len(results)} models already done (delete {SAVE} to start over)")

for frac in exp.train_fractions:
    for seed in range(exp.n_scarcity_seeds):
        sub = subsample(frac, seed)
        # fewer runs per epoch means fewer updates: allow proportionally more epochs
        epochs = int(TrainConfig().max_epochs * min(4.0, 1.0 / frac))
        for det, key in (("D4", "x_res"), ("D3", "x_raw")):
            name = f"{det}_{frac}_{seed}"
            if name in results:
                continue
            t0 = time.time()
            tcfg = replace(TrainConfig(features=key), seed=seed, max_epochs=epochs)
            with contextlib.redirect_stdout(io.StringIO()):
                model, _ = train_model(sub, tcfg)
            results[name] = report(lambda r: predict_logits(model, r, key))
            json.dump(results, open(SAVE, "w"), indent=1)
            res = results[name]
            print(
                f"{det} {frac:>4.0%} of data ({len(sub['train'])} runs) seed {seed}: "
                f"ramp {res['ramp']['median_delay']:5.1f} s ({res['ramp']['rate']:.0%})  "
                f"staircase {res['staircase']['median_delay']:5.1f} s ({res['staircase']['rate']:.0%})  "
                f"({time.time() - t0:.0f}s)"
            )

# ---- summary: median over seeds, for each fraction (100% comes from steps 8 and 9) ----
full = {
    "D4": json.load(open(FULL_D4))["d4_per_seed"],
    "D3": json.load(open(FULL_D3))["d3_per_seed"],
}
fracs = list(exp.train_fractions) + [1.0]


def rows(det, frac):
    if frac == 1.0:
        return full[det]
    return [results[f"{det}_{frac}_{s}"] for s in range(exp.n_scarcity_seeds)]


def stat(det, frac, typ, field):
    return np.array([r[typ][field] for r in rows(det, frac)])


for typ in ("ramp", "staircase"):
    print(f"\n{typ}: median delay in s (detection rate) | median over seeds")
    print(f"{'data used':>10}   {'D4 residuals':>18}   {'D3 raw':>18}")
    for frac in fracs:
        cells = []
        for det in ("D4", "D3"):
            d, rate = stat(det, frac, typ, "median_delay"), stat(det, frac, typ, "rate")
            cells.append(f"{np.median(d):6.1f}  ({np.mean(rate):4.0%})")
        print(f"{frac:>10.0%}   {cells[0]:>18}   {cells[1]:>18}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, typ in zip(axes, ("ramp", "staircase")):
    for det, color in (("D4", "C0"), ("D3", "C2")):
        med = [np.median(stat(det, f, typ, "median_delay")) for f in fracs]
        lo = [stat(det, f, typ, "median_delay").min() for f in fracs]
        hi = [stat(det, f, typ, "median_delay").max() for f in fracs]
        ax.plot([f * 100 for f in fracs], med, "o-", c=color, label=det)
        ax.fill_between([f * 100 for f in fracs], lo, hi, color=color, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xticks([f * 100 for f in fracs])
    ax.set_xticklabels([f"{f:.0%}" for f in fracs])
    ax.set_title(f"{typ}: median delay vs training data")
    ax.set_xlabel("share of training runs used")
    ax.set_ylabel("s")
    ax.set_ylim(bottom=0)
    ax.legend()
plt.tight_layout()
plt.savefig("results/step10_scarcity.png", dpi=120)
