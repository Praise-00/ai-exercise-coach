"""Propose repetition boundaries from the hip-height trace (numpy only).

The proposal says repetitions are segmented manually in the first version.
This module only *suggests* start and end frames; you check each one against
the video (or the contact sheets) and correct the CSV before labelling.

Signal: mid-hip vertical position in the image (y grows downward, so a squat
bottom is a peak). Standing level is a low percentile of the signal.
"""
from __future__ import annotations

import numpy as np

L_HIP, R_HIP = 23, 24


def hip_signal(image_landmarks: np.ndarray) -> np.ndarray:
    """(T, 33, 3) normalized image landmarks -> (T,) mid-hip y, gaps interpolated."""
    y = 0.5 * (image_landmarks[:, L_HIP, 1] + image_landmarks[:, R_HIP, 1])
    good = np.isfinite(y)
    if good.sum() < 2:
        raise ValueError("person not detected in enough frames")
    idx = np.arange(len(y))
    return np.interp(idx, idx[good], y[good])


def _smooth(x, win):
    if win <= 1:
        return x
    k = np.ones(win) / win
    pad = win // 2
    return np.convolve(np.pad(x, pad, mode="edge"), k, mode="valid")[:len(x)]


def propose(signal: np.ndarray, fps: float, min_rep_s: float = 0.8,
            depth_frac: float = 0.5, standing_frac: float = 0.15) -> list[tuple[int, int, int]]:
    """Return [(start, bottom, end), ...] frame indices, one per detected squat.

    depth_frac: a bottom must drop at least this fraction of the signal range.
    standing_frac: start/end are where the hip is within this fraction of standing.
    """
    s = _smooth(np.asarray(signal, float), max(1, int(round(0.15 * fps))))
    stand, low = np.percentile(s, 10), np.percentile(s, 95)
    rng = low - stand
    if rng <= 1e-6:
        return []
    min_dist = max(1, int(round(min_rep_s * fps)))
    is_peak = np.zeros(len(s), bool)
    for i in range(len(s)):
        lo, hi = max(0, i - min_dist // 2), min(len(s), i + min_dist // 2 + 1)
        is_peak[i] = s[i] == s[lo:hi].max() and s[i] > stand + depth_frac * rng
    peaks = []
    for i in np.flatnonzero(is_peak):        # merge flat tops
        if not peaks or i - peaks[-1] >= min_dist:
            peaks.append(int(i))
    thr = stand + standing_frac * rng
    reps, prev_end = [], 0
    for k, b in enumerate(peaks):
        nxt = peaks[k + 1] if k + 1 < len(peaks) else len(s) - 1
        start = b
        while start > prev_end and s[start] > thr:
            start -= 1
        end = b
        while end < nxt and s[end] > thr:
            end += 1
        if k + 1 < len(peaks) and end >= nxt:     # never reached standing between reps
            end = b + int(np.argmin(s[b:nxt + 1]))
        reps.append((int(start), int(b), int(end)))
        prev_end = end
    return reps
