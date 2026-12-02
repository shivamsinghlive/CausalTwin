"""Trajectory-similarity metrics (PRIMARY causal axis).

DTW is implemented in-house (classic dynamic-programming alignment, Sakoe & Chiba
1978) so the suite has no hard dependency on tslearn; if tslearn is installed it is
used for a small speed-up. Time-to-event uses a simple first-crossing definition.
"""

from __future__ import annotations

import numpy as np


def dtw_distance(a, b) -> float:
    """Dynamic Time Warping distance between two 1-D sequences."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


def mean_dtw(real_trajs, synth_trajs) -> float:
    """Mean DTW between paired (or population-matched) trajectories.

    real_trajs, synth_trajs: (n, horizon). If lengths differ, pairs up to min(n).
    """
    real = np.asarray(real_trajs, float)
    synth = np.asarray(synth_trajs, float)
    k = min(len(real), len(synth))
    return float(np.mean([dtw_distance(real[i], synth[i]) for i in range(k)]))


def trajectory_mse(real_trajs, synth_trajs) -> float:
    real = np.asarray(real_trajs, float)
    synth = np.asarray(synth_trajs, float)
    k = min(len(real), len(synth))
    return float(np.mean((real[:k] - synth[:k]) ** 2))


def time_to_event(trajs, threshold) -> np.ndarray:
    """First timestep each trajectory crosses ``threshold`` (else horizon)."""
    trajs = np.asarray(trajs, float)
    horizon = trajs.shape[1]
    tte = np.full(len(trajs), horizon)
    for i, tr in enumerate(trajs):
        idx = np.where(tr >= threshold)[0]
        if idx.size:
            tte[i] = idx[0]
    return tte
