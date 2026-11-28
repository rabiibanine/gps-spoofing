"""Step 8: train D4 many times with different seeds. How much does the result depend on luck?"""

import contextlib
import io
import json
import os
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from gps_spoofing.config import DatasetConfig, ExperimentConfig, TrainConfig
from gps_spoofing.dataset import TYPES, load_dataset, make_record
from gps_spoofing.detectors import cusum_score
from gps_spoofing.metrics import calibrate_threshold, evaluate_records, run_statistic
from gps_spoofing.train import predict_logits, train_model

exp = ExperimentConfig()
tcfg = TrainConfig(features="x_res")
data = load_dataset(DatasetConfig().path)
split, norms, base = data["split"], data["norms"], data["base_config"]

# fresh clean runs, used ONLY to set the thresholds
calib = []
for s in range(100):
    rec = make_record(replace(base, attack_type="none", seed=8000 + s))
    rec["x_res"] = (rec["f_res"] - norms["res"][0]) / norms["res"][1]
    calib.append(rec)
test = split["test"]
test_clean = [r for r in test if r["attack_type"] == "none"]


def report(score_fn) -> dict:
    """Threshold on the calibration runs, then results on the test runs."""
    thr = calibrate_threshold([score_fn(r) for r in calib], exp.target_fa, exp.alarm_k)
    out = {}
    for typ in TYPES[1:]:
        runs = [r for r in test if r["attack_type"] == typ]
        out[typ] = evaluate_records(
            runs, [score_fn(r) for r in runs], thr, base.dt, exp.alarm_k
        )
    # does the threshold hold on clean runs it never saw?
    out["false_alarm_rate"] = float(
        np.mean([run_statistic(score_fn(r), exp.alarm_k) > thr for r in test_clean])
    )
    return out


results = {
    "D1 NIS": report(lambda r: r["f_res"][:, 2]),
    "D2 CUSUM": report(lambda r: cusum_score(r["f_res"][:, :2], exp.kappa)),
}

# results are saved after every seed, so an interrupted run can simply be started again
SAVE = "results/step8_d4_seeds.json"
d4 = []
if os.path.exists(SAVE):
    d4 = json.load(open(SAVE))["d4_per_seed"]
    print(f"resuming: {len(d4)} seeds already done (delete {SAVE} to start over)")

for seed in range(len(d4), exp.n_train_seeds):
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # hide the epoch lines
        model, _ = train_model(split, replace(tcfg, seed=seed))
    res = report(lambda r: predict_logits(model, r, "x_res"))
    d4.append(res)
    with open(SAVE, "w") as f:
        json.dump({"baselines": results, "d4_per_seed": d4}, f, indent=1)
    print(
        f"seed {seed}: ramp {res['ramp']['median_delay']:5.1f} s   "
        f"staircase {res['staircase']['median_delay']:5.1f} s   "
        f"jump {res['jump']['median_delay']:4.1f} s   "
        f"false alarms on clean test runs {res['false_alarm_rate']:.0%}   ({time.time() - t0:.0f}s)"
    )

print(
    f"\nMedian delay (s) over the test runs; D4 summarised over {exp.n_train_seeds} training seeds"
)
print(
    f"{'attack':<11}{'D1 NIS':>9}{'D2 CUSUM':>10}{'D4 median':>11}{'D4 min':>8}{'D4 max':>8}{'seeds beating D2':>19}"
)
for typ in TYPES[1:]:
    delays = np.array([r[typ]["median_delay"] for r in d4])
    d2 = results["D2 CUSUM"][typ]["median_delay"]
    print(
        f"{typ:<11}{results['D1 NIS'][typ]['median_delay']:>9.1f}{d2:>10.1f}"
        f"{np.median(delays):>11.1f}{delays.min():>8.1f}{delays.max():>8.1f}"
        f"{int((delays < d2).sum()):>14}/{len(delays)}"
    )

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, typ in zip(axes, TYPES[1:]):
    delays = [r[typ]["median_delay"] for r in d4]
    ax.scatter(
        range(len(delays)), delays, c="C0", label="D4, one dot per training seed"
    )
    ax.axhline(
        results["D2 CUSUM"][typ]["median_delay"], color="C1", ls="--", label="D2 CUSUM"
    )
    ax.axhline(
        results["D1 NIS"][typ]["median_delay"], color="C3", ls=":", label="D1 NIS"
    )
    ax.set_title(f"{typ}: median detection delay")
    ax.set_xlabel("training seed")
    ax.set_ylabel("s")
    ax.set_ylim(bottom=0)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/step8_seeds.png", dpi=120)
