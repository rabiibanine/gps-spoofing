"""Step 7: train D4 (LSTM on Kalman residuals) and compare it with D1 and D2."""

import os
from dataclasses import replace

import torch

from gps_spoofing.config import DatasetConfig, ExperimentConfig, TrainConfig
from gps_spoofing.dataset import TYPES, load_dataset, make_record
from gps_spoofing.detectors import cusum_score
from gps_spoofing.metrics import calibrate_threshold, evaluate_records
from gps_spoofing.train import predict_logits, train_model

tcfg = TrainConfig(features="x_res", model_path="data/d4.pt")
exp = ExperimentConfig()
data = load_dataset(DatasetConfig().path)
split, norms, base = data["split"], data["norms"], data["base_config"]

# ---- 1. train (or load) the model ----
if os.path.exists(tcfg.model_path):
    from gps_spoofing.models import LSTMDetector

    model = LSTMDetector(split["train"][0][tcfg.features].shape[1], tcfg.hidden)
    model.load_state_dict(torch.load(tcfg.model_path))
    print(f"loaded {tcfg.model_path} (delete it to train again)")
else:
    print(
        f"training on {len(split['train'])} runs, validating on {len(split['val'])} runs"
    )
    model, history = train_model(split, tcfg)
    torch.save(model.state_dict(), tcfg.model_path)

# ---- 2. fresh clean runs, used ONLY to set the thresholds ----
print("\ngenerating 100 clean calibration runs...")
clean = []
for s in range(100):
    rec = make_record(replace(base, attack_type="none", seed=8000 + s))
    rec["x_res"] = (rec["f_res"] - norms["res"][0]) / norms["res"][1]
    clean.append(rec)


# ---- 3. scores of the three detectors for a run ----
def scores(rec):
    return {
        "D1 NIS": rec["f_res"][:, 2],
        "D2 CUSUM": cusum_score(rec["f_res"][:, :2], exp.kappa),
        "D4 LSTM": predict_logits(model, rec, "x_res"),
    }


clean_scores = [scores(r) for r in clean]
names = list(clean_scores[0])
thr = {
    n: calibrate_threshold([cs[n] for cs in clean_scores], exp.target_fa, exp.alarm_k)
    for n in names
}

# ---- 4. evaluate on the TEST runs (never used for training or thresholds) ----
test = split["test"]
test_scores = [scores(r) for r in test]
print(f"\nSame false-alarm target for all: {exp.target_fa:.0%} of clean runs")
print(
    f"{'attack':<11}{'detector':<10}{'detected':>10}{'median delay':>14}{'true dev. at alarm':>20}"
)
for typ in TYPES[1:]:
    idx = [i for i, r in enumerate(test) if r["attack_type"] == typ]
    runs = [test[i] for i in idx]
    for n in names:
        res = evaluate_records(
            runs, [test_scores[i][n] for i in idx], thr[n], base.dt, exp.alarm_k
        )
        print(
            f"{typ:<11}{n:<10}{res['rate']:>9.0%}{res['median_delay']:>12.1f} s{res['mean_dev']:>17.1f} m"
        )
