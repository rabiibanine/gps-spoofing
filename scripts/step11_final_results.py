"""Step 11: freeze the final results.

1. train the D4 candidates (one per seed) and keep the one with the lowest VALIDATION loss
2. set the thresholds of D1, D2 and the chosen D4 on clean calibration runs, save them
3. rebuild the final tables and figures from the result files of steps 8, 9 and 10
"""

import contextlib
import csv
import io
import json
import os
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import torch

from gps_spoofing.config import DatasetConfig, ExperimentConfig, TrainConfig
from gps_spoofing.dataset import TYPES, load_dataset, make_record
from gps_spoofing.detectors import cusum_score
from gps_spoofing.metrics import calibrate_threshold, evaluate_records, run_statistic
from gps_spoofing.models import LSTMDetector
from gps_spoofing.train import predict_logits, train_model

FINAL_DIR = "data/final"
VAL_FILE = "results/final_val_losses.json"
os.makedirs(FINAL_DIR, exist_ok=True)

exp = ExperimentConfig()
tcfg = TrainConfig(features="x_res")
data = load_dataset(DatasetConfig().path)
split, norms, base = data["split"], data["norms"], data["base_config"]
test = split["test"]
test_clean = [r for r in test if r["attack_type"] == "none"]

# ---------- 1. train the candidates, keep the best by VALIDATION loss ----------
val_losses = json.load(open(VAL_FILE)) if os.path.exists(VAL_FILE) else {}
for seed in range(exp.n_train_seeds):
    path = f"{FINAL_DIR}/d4_seed{seed}.pt"
    if os.path.exists(path) and str(seed) in val_losses:
        continue
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        model, history = train_model(split, replace(tcfg, seed=seed))
    torch.save(model.state_dict(), path)
    val_losses[str(seed)] = min(v for _, v in history)  # best validation loss
    json.dump(val_losses, open(VAL_FILE, "w"), indent=1)
    print(
        f"seed {seed}: best validation loss {val_losses[str(seed)]:.4f}  ({time.time() - t0:.0f}s)"
    )

best_seed = int(min(val_losses, key=val_losses.get))
print(
    f"\nchosen D4: seed {best_seed} (lowest validation loss {val_losses[str(best_seed)]:.4f})"
)
model = LSTMDetector(split["train"][0]["x_res"].shape[1], tcfg.hidden)
model.load_state_dict(torch.load(f"{FINAL_DIR}/d4_seed{best_seed}.pt"))
torch.save(
    {
        "state_dict": model.state_dict(),
        "hidden": tcfg.hidden,
        "norms_res": norms["res"],
        "seed": best_seed,
    },
    f"{FINAL_DIR}/d4_final.pt",
)

# ---------- 2. thresholds on clean calibration runs ----------
calib = []
for s in range(100):
    rec = make_record(replace(base, attack_type="none", seed=8000 + s))
    rec["x_res"] = (rec["f_res"] - norms["res"][0]) / norms["res"][1]
    calib.append(rec)

score_fns = {
    "D1 NIS": lambda r: r["f_res"][:, 2],
    "D2 CUSUM": lambda r: cusum_score(r["f_res"][:, :2], exp.kappa),
    "D4 LSTM": lambda r: predict_logits(model, r, "x_res"),
}
thresholds = {
    n: calibrate_threshold([f(r) for r in calib], exp.target_fa, exp.alarm_k)
    for n, f in score_fns.items()
}
json.dump(
    {
        "thresholds": thresholds,
        "alarm_k": exp.alarm_k,
        "target_fa": exp.target_fa,
        "kappa": exp.kappa,
        "d4_seed": best_seed,
    },
    open(f"{FINAL_DIR}/thresholds.json", "w"),
    indent=1,
)
print("thresholds:", {n: round(t, 2) for n, t in thresholds.items()})

# ---------- 3. official test numbers of the chosen model ----------
official = {}
for n, f in score_fns.items():
    out = {}
    for typ in TYPES[1:]:
        runs = [r for r in test if r["attack_type"] == typ]
        out[typ] = evaluate_records(
            runs, [f(r) for r in runs], thresholds[n], base.dt, exp.alarm_k
        )
    out["false_alarm_rate"] = float(
        np.mean([run_statistic(f(r), exp.alarm_k) > thresholds[n] for r in test_clean])
    )
    official[n] = out

# ---------- 4. tables and figures from steps 8, 9, 10 ----------
s8 = json.load(open("results/step8_d4_seeds.json"))
d4, base_res = s8["d4_per_seed"], s8["baselines"]
d3 = (
    json.load(open("results/step9_d3_seeds.json"))["d3_per_seed"]
    if os.path.exists("results/step9_d3_seeds.json")
    else None
)
scar = (
    json.load(open("results/step10_scarcity.json"))
    if os.path.exists("results/step10_scarcity.json")
    else None
)


def agg(rows, typ):
    delays = np.array([r[typ]["median_delay"] for r in rows])
    return {
        "median": float(np.median(delays)),
        "min": float(delays.min()),
        "max": float(delays.max()),
        "rate": float(np.mean([r[typ]["rate"] for r in rows])),
        "dev": float(np.nanmedian([r[typ]["mean_dev"] for r in rows])),
    }


lines = [
    "# Final results",
    "",
    f"Same false-alarm target for every detector: {exp.target_fa:.0%} of clean runs; "
    f"alarm after {exp.alarm_k} positive steps in a row; thresholds set on 100 clean runs.",
    "",
    f"## Main comparison (test runs; LSTMs over {len(d4)} training seeds)",
    "",
    "| Attack | Detector | Median delay (s) | Range over seeds (s) | Detected | True deviation at alarm (m) |",
    "|---|---|---|---|---|---|",
]
csv_rows = [
    [
        "attack",
        "detector",
        "median_delay_s",
        "min_s",
        "max_s",
        "detection_rate",
        "deviation_m",
    ]
]
for typ in TYPES[1:]:
    entries = [
        ("D1 NIS", [base_res["D1 NIS"]]),
        ("D2 CUSUM", [base_res["D2 CUSUM"]]),
        ("D4 LSTM (residuals)", d4),
    ]
    if d3:
        entries.insert(2, ("D3 LSTM (raw)", d3))
    for name, rows in entries:
        a = agg(rows, typ)
        rng_txt = "-" if len(rows) == 1 else f"{a['min']:.1f} - {a['max']:.1f}"
        lines.append(
            f"| {typ} | {name} | {a['median']:.1f} | {rng_txt} | {a['rate']:.0%} | {a['dev']:.1f} |"
        )
        csv_rows.append(
            [
                typ,
                name,
                round(a["median"], 2),
                round(a["min"], 2),
                round(a["max"], 2),
                round(a["rate"], 3),
                round(a["dev"], 2),
            ]
        )
lines += [
    "",
    f"False alarm rate on the {len(test_clean)} clean test runs: "
    + ", ".join(
        f"{n} {np.mean([r['false_alarm_rate'] for r in rows]):.0%}"
        for n, rows in [
            ("D1", [base_res["D1 NIS"]]),
            ("D2", [base_res["D2 CUSUM"]]),
            ("D4", d4),
        ]
        + ([("D3", d3)] if d3 else [])
    )
    + ".",
]

lines += [
    "",
    f"## The single D4 kept for the demo (seed {best_seed}, chosen by validation loss)",
    "",
    "| Attack | D1 NIS | D2 CUSUM | D4 (chosen) |",
    "|---|---|---|---|",
]
for typ in TYPES[1:]:
    cells = [
        f"{official[n][typ]['median_delay']:.1f} s ({official[n][typ]['rate']:.0%})"
        for n in score_fns
    ]
    lines.append(f"| {typ} | " + " | ".join(cells) + " |")

if scar and d3:
    lines += [
        "",
        "## Hypothesis A, data scarcity: median delay (s) and detection rate",
        "",
        "| Training data | Ramp D4 | Ramp D3 | Staircase D4 | Staircase D3 |",
        "|---|---|---|---|---|",
    ]
    for frac in list(exp.train_fractions) + [1.0]:
        cells = []
        for typ in ("ramp", "staircase"):
            for det in ("D4", "D3"):
                rows = (
                    (d4 if det == "D4" else d3)
                    if frac == 1.0
                    else [
                        scar[f"{det}_{frac}_{s}"] for s in range(exp.n_scarcity_seeds)
                    ]
                )
                a = agg(rows, typ)
                cells.append(f"{a['median']:.1f} ({a['rate']:.0%})")
        lines.append(f"| {frac:.0%} | " + " | ".join(cells) + " |")

open("results/final_table.md", "w").write("\n".join(lines) + "\n")
with open("results/final_results.csv", "w", newline="") as f:
    csv.writer(f).writerows(csv_rows)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
rng = np.random.default_rng(0)
for ax, typ in zip(axes, TYPES[1:]):
    ax.bar(
        [0, 1],
        [
            base_res["D1 NIS"][typ]["median_delay"],
            base_res["D2 CUSUM"][typ]["median_delay"],
        ],
        color=["C3", "C1"],
        alpha=0.8,
    )
    groups = (
        [(2, "D3 raw", d3, "C2"), (3, "D4 residuals", d4, "C0")]
        if d3
        else [(2, "D4 residuals", d4, "C0")]
    )
    for x, _, rows, color in groups:
        vals = [r[typ]["median_delay"] for r in rows]
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(vals)), vals, c=color, s=25)
        ax.hlines(np.median(vals), x - 0.3, x + 0.3, color="k")
    ax.set_xticks(range(2 + len(groups)))
    ax.set_xticklabels(["D1 NIS", "D2 CUSUM"] + [g[1] for g in groups])
    ax.set_title(f"{typ}: median detection delay (s)")
    ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig("results/final_comparison.png", dpi=130)

print(
    "\nwritten: results/final_table.md, results/final_results.csv, results/final_comparison.png"
)
print(f"         {FINAL_DIR}/d4_final.pt, {FINAL_DIR}/thresholds.json")
