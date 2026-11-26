"""Generate many simulated runs, turn them into features + labels, split BY RUN."""

import pickle
from dataclasses import replace

import numpy as np

from gps_spoofing.config import Config, DatasetConfig
from gps_spoofing.simulation import run_simulation

TYPES = ("none", "jump", "ramp", "staircase")


def sample_run_config(
    base: Config, dcfg: DatasetConfig, rng: np.random.Generator, seed: int
) -> Config:
    """A random attack setting for one run."""
    typ = str(rng.choice(TYPES, p=dcfg.type_probs))
    lo, hi = np.log(dcfg.ramp_range)
    return replace(
        base,
        seed=seed,
        attack_type=typ,
        attack_start=float(rng.uniform(*dcfg.start_range)),
        jump_size=float(rng.uniform(*dcfg.jump_range)),
        ramp_rate=float(np.exp(rng.uniform(lo, hi))),
        step_size=float(rng.uniform(*dcfg.step_size_range)),
        step_interval=float(rng.uniform(*dcfg.step_interval_range)),
    )


def residual_features(out: dict) -> np.ndarray:
    """Input of D4: what the Kalman filter noticed. Shape (T, 3)."""
    r_x = out["nu_x"] / np.sqrt(out["S_xx"])
    r_y = out["nu_y"] / np.sqrt(out["S_yy"])
    return np.column_stack([r_x, r_y, out["nis"]])


def raw_features(out: dict, dt: float) -> np.ndarray:
    """Input of D3: raw sensor readings only, nothing from the Kalman filter. Shape (T, 6).

    GPS displacement per step, odometer speed, gyro yaw rate, and the heading obtained by
    integrating the gyro (dead reckoning) as cos/sin.
    """
    gx, gy = out["gnss_x"], out["gnss_y"]
    d_gx = np.diff(gx, prepend=gx[0])
    d_gy = np.diff(gy, prepend=gy[0])
    d = out["route"][1] - out["route"][0]
    theta0 = np.arctan2(d[1], d[0])  # the car knows its starting heading
    theta_dr = theta0 + np.cumsum(out["yaw_rate_meas"]) * dt
    return np.column_stack(
        [
            d_gx,
            d_gy,
            out["speed_meas"],
            out["yaw_rate_meas"],
            np.cos(theta_dr),
            np.sin(theta_dr),
        ]
    )


def make_record(cfg: Config) -> dict:
    out = run_simulation(cfg)
    return {
        "f_res": residual_features(out),
        "f_raw": raw_features(out, cfg.dt),
        "label": out["label"].astype(np.int8),
        "cte": out["cte"],
        "t": out["t"],
        "offset": out["attack_offset"],
        "attack_type": cfg.attack_type,
        "attack_start": cfg.attack_start,
        "seed": cfg.seed,
    }


def generate_records(base: Config, dcfg: DatasetConfig, progress: bool = True) -> list:
    rng = np.random.default_rng(dcfg.seed_start)  # draws the attack settings
    records = []
    for i in range(dcfg.n_runs):
        cfg = sample_run_config(base, dcfg, rng, seed=dcfg.seed_start + i)
        records.append(make_record(cfg))
        if progress and (i + 1) % 50 == 0:
            print(f"  generated {i + 1}/{dcfg.n_runs} runs")
    return records


def split_by_run(records: list, dcfg: DatasetConfig) -> dict:
    """Split whole runs into train/val/test, keeping each attack type in proportion."""
    rng = np.random.default_rng(dcfg.seed_start + 999)
    split = {"train": [], "val": [], "test": []}
    for typ in TYPES:
        group = [r for r in records if r["attack_type"] == typ]
        order = rng.permutation(len(group))
        n_tr = int(round(dcfg.frac_train * len(group)))
        n_va = int(round(dcfg.frac_val * len(group)))
        for rank, idx in enumerate(order):
            part = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"
            split[part].append(group[idx])
    return split


def fit_normalizer(runs: list, key: str):
    """Mean and std of each feature, computed on the TRAIN runs only."""
    x = np.concatenate([r[key] for r in runs])
    return x.mean(axis=0), x.std(axis=0) + 1e-8


def add_normalized(split: dict) -> dict:
    """Add x_res / x_raw (standardised features) to every run. Returns the normalisers."""
    norms = {
        "res": fit_normalizer(split["train"], "f_res"),
        "raw": fit_normalizer(split["train"], "f_raw"),
    }
    for runs in split.values():
        for r in runs:
            r["x_res"] = (r["f_res"] - norms["res"][0]) / norms["res"][1]
            r["x_raw"] = (r["f_raw"] - norms["raw"][0]) / norms["raw"][1]
    return norms


def save_dataset(
    path: str, split: dict, norms: dict, base: Config, dcfg: DatasetConfig
) -> None:
    with open(path, "wb") as f:
        pickle.dump(
            {
                "split": split,
                "norms": norms,
                "base_config": base,
                "dataset_config": dcfg,
            },
            f,
        )


def load_dataset(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
