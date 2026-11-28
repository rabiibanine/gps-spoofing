"""Detectors D1 (NIS) and D2 (CUSUM). Each turns a run into a SCORE per time step.
A high score means 'looks like an attack'. The alarm rule is applied separately."""

import numpy as np


def score_nis(out: dict) -> np.ndarray:
    """D1: the NIS of the Kalman filter at each step (memoryless)."""
    return out["nis"]


def cusum_score(r: np.ndarray, kappa: float = 0.2) -> np.ndarray:
    """Two-sided CUSUM on normalised residuals r, shape (T, 2): one column per axis.

    g+ grows when residuals lean positive, g- when they lean negative. kappa is the
    'allowance': residuals smaller than kappa never build up. The score is the largest
    of the four sums.
    """
    g_pos = np.zeros(2)
    g_neg = np.zeros(2)
    score = np.zeros(len(r))
    for i, ri in enumerate(r):
        g_pos = np.maximum(0.0, g_pos + ri - kappa)
        g_neg = np.maximum(0.0, g_neg - ri - kappa)
        score[i] = max(g_pos.max(), g_neg.max())
    return score


def score_cusum(out: dict, kappa: float = 0.2) -> np.ndarray:
    """D2 from a simulation output: CUSUM on the normalised residuals nu / sqrt(S)."""
    r = np.column_stack(
        [out["nu_x"] / np.sqrt(out["S_xx"]), out["nu_y"] / np.sqrt(out["S_yy"])]
    )
    return cusum_score(r, kappa)
