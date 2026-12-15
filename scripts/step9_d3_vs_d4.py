"""Step 9: train D3 (LSTM on RAW sensors) with the same seeds as D4 and compare them.
Hypothesis A: Kalman residuals are a better input than raw data (D4 vs D3)."""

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

D4_FILE = "results/step8_d4_seeds.json"  # produced by step 8
SAVE = "results/step9_d3_seeds.json"

if not os.path.exists(D4_FILE):
    sys.exit(f"{D4_FILE} not found: run scripts/step8_multiseed_experiment.py first")

exp = ExperimentConfig()
tcfg = TrainConfig(features="x_raw")  # D3: raw sensor features only
data = load_dataset(DatasetConfig().path)
split, norms, base = data["split"], data["norms"], data["base_config"]

# fresh clean runs, used ONLY to set the thresholds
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


saved4 = json.load(open(D4_FILE))
d4 = saved4["d4_per_seed"]
baselines = saved4["baselines"]  # D1 and D2, same recipe as step 8

d3 = []
if os.path.exists(SAVE):
    d3 = json.load(open(SAVE))["d3_per_seed"]
    print(f"resuming: {len(d3)} seeds already done (delete {SAVE} to start over)")

for seed in range(len(d3), exp.n_train_seeds):
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        model, _ = train_model(split, replace(tcfg, seed=seed))
    res = report(lambda r: predict_logits(model, r, "x_raw"))
    d3.append(res)
    with open(SAVE, "w") as f:
        json.dump({"d3_per_seed": d3}, f, indent=1)
    print(
        f"seed {seed}: ramp {res['ramp']['median_delay']:5.1f} s "
        f"(detected {res['ramp']['rate']:.0%})   "
        f"staircase {res['staircase']['median_delay']:5.1f} s (detected {res['staircase']['rate']:.0%})   "
        f"jump {res['jump']['median_delay']:4.1f} s   "
        f"false alarms {res['false_alarm_rate']:.0%}   ({time.time() - t0:.0f}s)"
    )


def summary(rows, typ):
    delays = np.array([r[typ]["median_delay"] for r in rows])
    rates = np.array([r[typ]["rate"] for r in rows])
    return delays, rates


print(
    f"\nMedian detection delay (s). LSTMs summarised over {len(d3)} training seeds each"
)
print(
    f"{'attack':<11}{'D1':>7}{'D2':>7}   {'D4 median (min-max)':<24}{'D3 median (min-max)':<24}{'min detected D3':>16}"
)
for typ in TYPES[1:]:
    a, _ = summary(d4, typ)
    b, rb = summary(d3, typ)
    print(
        f"{typ:<11}{baselines['D1 NIS'][typ]['median_delay']:>7.1f}{baselines['D2 CUSUM'][typ]['median_delay']:>7.1f}   "
        f"{np.median(a):>5.1f} ({a.min():.1f}-{a.max():.1f})".ljust(35)
        + f"{np.median(b):>5.1f} ({b.min():.1f}-{b.max():.1f})".ljust(24)
        + f"{rb.min():>12.0%}"
    )
print(
    f"\nfalse alarm rate on clean test runs (target {exp.target_fa:.0%}): "
    f"D4 {np.mean([r['false_alarm_rate'] for r in d4]):.0%}   "
    f"D3 {np.mean([r['false_alarm_rate'] for r in d3]):.0%}"
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, typ in zip(axes, TYPES[1:]):
    ax.scatter(
        np.zeros(len(d4)) + np.random.default_rng(0).uniform(-0.1, 0.1, len(d4)),
        [r[typ]["median_delay"] for r in d4],
        c="C0",
        label="D4 (residuals)",
    )
    ax.scatter(
        1 + np.random.default_rng(1).uniform(-0.1, 0.1, len(d3)),
        [r[typ]["median_delay"] for r in d3],
        c="C2",
        label="D3 (raw)",
    )
    ax.axhline(
        baselines["D2 CUSUM"][typ]["median_delay"],
        color="C1",
        ls="--",
        label="D2 CUSUM",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["D4", "D3"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(f"{typ}: median delay, one dot per seed")
    ax.set_ylabel("s")
    ax.set_ylim(bottom=0)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/step9_d3_vs_d4.png", dpi=120)
