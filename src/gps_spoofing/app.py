"""Streamlit interface: simulate one GPS-spoofing attack and watch the detectors react.

Run from the project root:   uv run streamlit run src/gps_spoofing/app.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from gps_spoofing.config import Config
from gps_spoofing.dataset import residual_features
from gps_spoofing.detectors import score_cusum
from gps_spoofing.metrics import attack_start_index, first_alarm
from gps_spoofing.models import LSTMDetector
from gps_spoofing.simulation import run_simulation
from gps_spoofing.train import predict_logits

FINAL_DIR = "data/final"
NAMES = ["D1 NIS", "D2 CUSUM", "D4 LSTM"]
COLORS = {"D1 NIS": "tab:red", "D2 CUSUM": "tab:orange", "D4 LSTM": "tab:blue"}

st.set_page_config(page_title="GPS spoofing detection simulator", layout="wide")


@st.cache_resource
def load_detectors():
    """The saved D4 model, its feature normaliser and the thresholds of the three detectors."""
    ckpt = torch.load(f"{FINAL_DIR}/d4_final.pt", weights_only=False)  # our own file
    model = LSTMDetector(3, ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(f"{FINAL_DIR}/thresholds.json") as f:
        info = json.load(f)
    return model, ckpt["norms_res"], info


if not os.path.exists(f"{FINAL_DIR}/d4_final.pt"):
    st.error(
        "Missing data/final/d4_final.pt: run scripts/step11_final_results.py first."
    )
    st.stop()
model, (norm_mean, norm_std), info = load_detectors()
thr, K = info["thresholds"], info["alarm_k"]

st.title("GPS spoofing against an autonomous vehicle")
st.caption(
    "A virtual car follows a route. An attacker corrupts its GPS readings, the car steers from "
    "what it believes, and three detectors try to notice."
)
tab_sim, tab_res, tab_how = st.tabs(["Simulator", "Final results", "How it works"])

# ------------------------------------------------------------------ sidebar controls
with st.sidebar:
    st.header("Scenario")
    attack = st.selectbox("Attack type", ["ramp", "staircase", "jump", "none"])
    start = st.slider("Attack starts at (s)", 30.0, 80.0, 40.0, 1.0)
    jump, ramp, step_size, step_interval = 10.0, 0.3, 1.0, 3.0
    if attack == "jump":
        jump = st.slider("Jump size (m)", 5.0, 20.0, 10.0, 0.5)
    elif attack == "ramp":
        ramp = st.slider("Ramp rate (m/s)", 0.1, 1.0, 0.3, 0.05)
    elif attack == "staircase":
        step_size = st.slider("Stair size (m)", 0.5, 2.0, 1.0, 0.1)
        step_interval = st.slider("Seconds between stairs", 2.0, 5.0, 3.0, 0.5)
    seed = st.number_input("Random seed (sensor noise)", 0, 10_000, 7, 1)
    from_estimate = st.checkbox(
        "Car steers from its Kalman estimate",
        value=True,
        help="Untick to see that the attack only works because the car "
        "trusts its own position estimate.",
    )
    st.caption(
        f"Detector thresholds were set once, for a {info['target_fa']:.0%} false-alarm rate "
        f"on clean runs. An alarm needs {K} positive steps in a row."
    )

# ------------------------------------------------------------------ simulate + detect
cfg = Config(
    control_from_estimate=from_estimate,
    attack_type=attack,
    attack_start=start,
    jump_size=jump,
    ramp_rate=ramp,
    step_size=step_size,
    step_interval=step_interval,
    seed=int(seed),
)
out = run_simulation(cfg)
t = out["t"]
x_res = (residual_features(out) - norm_mean) / norm_std
scores = {
    "D1 NIS": out["nis"],
    "D2 CUSUM": score_cusum(out, info["kappa"]),
    "D4 LSTM": predict_logits(model, {"x_res": x_res}, "x_res"),
}
start_idx = attack_start_index(t, start)

alarms = {}  # name -> (index of first alarm, is it a false alarm?)
for n in NAMES:
    i_any = first_alarm(scores[n], thr[n], K, 0)
    if i_any is None:
        alarms[n] = (None, False)
    elif attack != "none" and i_any < start_idx:
        alarms[n] = (i_any, True)  # before the attack: false alarm
    else:
        alarms[n] = (i_any, attack == "none")

with tab_sim:
    c1, c2, c3 = st.columns(3)
    c1.metric("Lie added to the GPS at the end", f"{out['attack_offset'][-1]:.1f} m")
    c2.metric("TRUE distance from the route at the end", f"{abs(out['cte'][-1]):.1f} m")
    believed = np.hypot(
        out["est_x"][-1] - out["x"][-1], out["est_y"][-1] - out["y"][-1]
    )
    c3.metric("Gap between belief and truth at the end", f"{believed:.1f} m")

    # ---- map
    fig, ax = plt.subplots(figsize=(12, 3.3))
    ax.plot(out["route"][:, 0], out["route"][:, 1], "k--", lw=1, label="planned route")
    ax.plot(out["x"], out["y"], color="tab:red", lw=1.8, label="TRUE path of the car")
    ax.plot(
        out["est_x"],
        out["est_y"],
        color="tab:blue",
        lw=1,
        alpha=0.8,
        label="where the car BELIEVES it is",
    )
    for n in NAMES:
        i, false_alarm = alarms[n]
        if i is not None:
            ax.scatter(
                out["x"][i],
                out["y"][i],
                s=90,
                color=COLORS[n],
                edgecolor="k",
                zorder=5,
                label=f"{n} alarm" + (" (false alarm)" if false_alarm else ""),
            )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    st.pyplot(fig)
    plt.close(fig)

    # ---- alarm table
    rows = []
    for n in NAMES:
        i, false_alarm = alarms[n]
        if i is None:
            rows.append(
                [
                    n,
                    "no alarm",
                    "-",
                    "-",
                    "attack missed" if attack != "none" else "correct",
                ]
            )
        elif false_alarm:
            rows.append(
                [n, f"{t[i]:.1f}", "-", f"{abs(out['cte'][i]):.1f}", "FALSE ALARM"]
            )
        else:
            delay = f"{t[i] - start:.1f}" if attack != "none" else "-"
            rows.append(
                [n, f"{t[i]:.1f}", delay, f"{abs(out['cte'][i]):.1f}", "detected"]
            )
    st.dataframe(
        pd.DataFrame(
            rows,
            columns=[
                "Detector",
                "First alarm (s)",
                "Delay after attack start (s)",
                "True distance from route at alarm (m)",
                "Result",
            ],
        ),
        hide_index=True,
        width="stretch",
    )

    # ---- deviation + scores
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(t, out["attack_offset"], color="gray", label="lie added to the GPS (m)")
        ax.plot(
            t, -out["cte"], color="tab:red", label="car's TRUE deviation from route (m)"
        )
        ax.axvline(start, color="k", ls=":", lw=1)
        for n in NAMES:
            if alarms[n][0] is not None:
                ax.axvline(t[alarms[n][0]], color=COLORS[n], lw=1.5, label=f"{n} alarm")
        ax.set_xlabel("time (s)")
        ax.legend(fontsize=8)
        ax.set_title("What the attacker adds vs what the car does")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, axes = plt.subplots(3, 1, figsize=(6, 5), sharex=True)
        for ax, n in zip(axes, NAMES):
            ax.plot(t, scores[n], lw=0.6, color=COLORS[n])
            ax.axhline(thr[n], color="k", ls="--", lw=1)
            ax.axvline(start, color="k", ls=":", lw=1)
            if alarms[n][0] is not None:
                ax.axvline(t[alarms[n][0]], color=COLORS[n], lw=1.5)
            ax.set_ylabel(n, fontsize=8)
        axes[-1].set_xlabel("time (s)")
        axes[0].set_title("Detector scores (dashed = alarm threshold)")
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Dotted line = attack start. Try the ramp with a low rate, then compare the three detectors. "
        "Untick 'Car steers from its Kalman estimate' to see the car ignore the attack."
    )

# ------------------------------------------------------------------ final results tab
with tab_res:
    if os.path.exists("results/final_table.md"):
        st.markdown(open("results/final_table.md").read())
    else:
        st.info("Run scripts/step11_final_results.py to produce the final tables.")
    for img, caption in [
        (
            "results/final_comparison.png",
            "Detection delay per attack type: one dot per training seed for the LSTMs.",
        ),
        (
            "results/step10_scarcity.png",
            "Delay as the training set shrinks (hypothesis A).",
        ),
    ]:
        if os.path.exists(img):
            st.image(img, caption=caption)
    if os.path.exists("results/final_results.csv"):
        st.download_button(
            "Download the main table (CSV)",
            open("results/final_results.csv").read(),
            file_name="final_results.csv",
        )

# ------------------------------------------------------------------ explanation tab
with tab_how:
    st.markdown("""
**What is simulated.** A car drives a route using a Kalman filter that fuses noisy GPS, speed and
gyro readings. An attacker adds a *lie* to the GPS reading (a jump, a ramp or a staircase). The car
steers from its own estimate, so the lie makes the real car leave the route.

**The detectors** (all raise an alarm after 3 positive steps in a row, with thresholds set for the same
false-alarm rate on clean runs):
- **D1 NIS**: tests each Kalman residual on its own. Fast on jumps, slow on gradual attacks.
- **D2 CUSUM**: accumulates small residuals over time. A strong classical baseline.
- **D4 LSTM**: a small neural network that reads the Kalman residuals and keeps a memory of them.
- (D3, an LSTM on raw sensors without the filter, is evaluated in the results tab but not shown live.)

**Two hypotheses tested.** (A) Kalman residuals are a better input for a learned detector than raw
sensor data. (B) A learned detector notices gradual drifts earlier than classical tests.

**Limits.** Everything is simulated: one route, synthetic attacks, modelled noise. The results say how
the detectors behave on this model of the attack, not on real roads.
""")
