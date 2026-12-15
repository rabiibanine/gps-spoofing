"""Alarm rule, threshold calibration and the evaluation numbers."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def run_statistic(score: np.ndarray, k: int = 3, start: int = 0) -> float:
    """Largest value v such that the score stayed above v for k steps in a row.
    An alarm is raised iff this exceeds the threshold."""
    s = score[start:]
    if len(s) < k:
        return -np.inf
    return float(sliding_window_view(s, k).min(axis=1).max())


def first_alarm(score: np.ndarray, threshold: float, k: int = 3, start: int = 0):
    """Index of the first step where the score has been above `threshold` k times in a row."""
    run = 0
    for i in range(start, len(score)):
        run = run + 1 if score[i] > threshold else 0
        if run >= k:
            return i
    return None


def calibrate_threshold(
    clean_scores: list, target_fa: float = 0.05, k: int = 3
) -> float:
    """Pick the threshold so that about `target_fa` of clean runs raise a false alarm."""
    stats = np.array([run_statistic(s, k) for s in clean_scores])
    return float(np.quantile(stats, 1.0 - target_fa))


def attack_start_index(t: np.ndarray, attack_start: float) -> int:
    """First step where the attack is active (same rule as the label: t >= attack_start).
    int(attack_start / dt) would be one step too early whenever attack_start is not a
    multiple of dt."""
    return int(np.searchsorted(t, attack_start, side="left"))


def evaluate(
    runs: list,
    scores: list,
    threshold: float,
    attack_start: float,
    dt: float,
    k: int = 3,
) -> dict:
    """Detection rate, delay and true deviation at the first alarm, over attacked runs."""
    delays, devs, hits = [], [], 0
    for out, score in zip(runs, scores):
        start_idx = attack_start_index(out["t"], attack_start)
        i = first_alarm(score, threshold, k, start=start_idx)
        remaining = out["t"][-1] - attack_start
        if i is None:
            delays.append(remaining)  # missed: counted as 'not before the end'
        else:
            hits += 1
            delays.append(out["t"][i] - attack_start)
            devs.append(abs(out["cte"][i]))
    return {
        "rate": hits / len(runs),
        "median_delay": float(np.median(delays)),
        "mean_dev": float(np.mean(devs)) if devs else float("nan"),
    }


def evaluate_records(
    records: list, scores: list, threshold: float, dt: float, k: int = 3
) -> dict:
    """Like `evaluate`, but each run has its own attack start (as in the dataset)."""
    delays, devs, hits = [], [], 0
    for rec, score in zip(records, scores):
        start_idx = attack_start_index(rec["t"], rec["attack_start"])
        i = first_alarm(score, threshold, k, start=start_idx)
        if i is None:
            delays.append(
                rec["t"][-1] - rec["attack_start"]
            )  # missed: 'not before the end'
        else:
            hits += 1
            delays.append(rec["t"][i] - rec["attack_start"])
            devs.append(abs(rec["cte"][i]))
    return {
        "rate": hits / len(records),
        "median_delay": float(np.median(delays)),
        "mean_dev": float(np.mean(devs)) if devs else float("nan"),
    }
