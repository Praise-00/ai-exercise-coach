"""Pose preprocessing shared by the UI-PRMD and webcam pipelines.

Every source is first mapped to the same 12 canonical joints in a common
right-handed frame (metres, y up). After that the steps are identical:

    clean (fill short gaps, reject long ones)
    -> normalize (centre on mid-hip, face +z, divide by torso length)
    -> features (knee and hip angles, trunk lean, depth, knee-in)
    -> resample to a fixed number of frames

Canonical frame after normalization: +x points from the right hip to the
left hip, +y is up, +z is the direction the person faces.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JOINTS = [
    "l_shoulder", "r_shoulder",
    "l_hip", "r_hip",
    "l_knee", "r_knee",
    "l_ankle", "r_ankle",
    "l_heel", "r_heel",
    "l_toe", "r_toe",
]
J = {name: i for i, name in enumerate(JOINTS)}

FEATURES = [
    "knee_angle_l", "knee_angle_r",   # degrees, 180 = straight leg
    "hip_angle_l", "hip_angle_r",     # degrees, shoulder-hip-knee, 180 = standing
    "trunk_lean",                     # degrees between torso and vertical
    "depth",                          # (mid-hip height - mean knee height) / torso length
    "knee_in_l", "knee_in_r",         # knee offset toward midline from hip-ankle line / torso length
]

# ---------------------------------------------------------------- sources

# UI-PRMD Vicon marker order (Vakanski et al., 2018, Table 2).
VICON_MARKERS = (
    "LFHD RFHD LBHD RBHD C7 T10 CLAV STRN RBAK LSHO LUPA LELB LFRM LWRA LWRB "
    "LFIN RSHO RUPA RELB RFRM RWRA RWRB RFIN LASI RASI LPSI RPSI LTHI LKNE "
    "LTIB LANK LHEE LTOE RTHI RKNE RTIB RANK RHEE RTOE"
).split()
_V = {m: i for i, m in enumerate(VICON_MARKERS)}

# Each canonical joint is the mean of these markers. Hips are a pelvis-marker
# proxy (mean of ASIS and PSIS on that side), not a true hip joint centre;
# knee and ankle are the lateral markers. Documented as a limitation.
VICON_TO_CANONICAL = {
    "l_shoulder": ["LSHO"], "r_shoulder": ["RSHO"],
    "l_hip": ["LASI", "LPSI"], "r_hip": ["RASI", "RPSI"],
    "l_knee": ["LKNE"], "r_knee": ["RKNE"],
    "l_ankle": ["LANK"], "r_ankle": ["RANK"],
    "l_heel": ["LHEE"], "r_heel": ["RHEE"],
    "l_toe": ["LTOE"], "r_toe": ["RTOE"],
}

# MediaPipe Pose landmark indices (BlazePose 33-point topology).
MEDIAPIPE_TO_CANONICAL = {
    "l_shoulder": 11, "r_shoulder": 12,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_toe": 31, "r_toe": 32,
}


def vicon_to_canonical(raw: np.ndarray) -> np.ndarray:
    """(T, 117) or (T, 39, 3) Vicon positions in mm, z up -> (T, 12, 3) metres, y up.

    All-zero markers are dropped markers and become NaN.
    """
    a = np.asarray(raw, dtype=float).reshape(len(raw), len(VICON_MARKERS), 3).copy()
    a[np.all(a == 0, axis=-1)] = np.nan
    out = np.empty((len(a), len(JOINTS), 3))
    for name, markers in VICON_TO_CANONICAL.items():
        idx = [_V[m] for m in markers]
        # nanmean leaves NaN only when every marker in the group is missing
        with np.errstate(invalid="ignore"):
            out[:, J[name]] = np.nanmean(a[:, idx], axis=1) if len(idx) > 1 else a[:, idx[0]]
    # Vicon (x fwd, y left, z up) -> canonical (x, y up, z) via a proper rotation
    x, y, z = out[..., 0], out[..., 1], out[..., 2]
    return np.stack([x, z, -y], axis=-1) / 1000.0


def mediapipe_to_canonical(landmarks: np.ndarray, visibility: np.ndarray | None = None,
                           min_visibility: float = 0.5) -> np.ndarray:
    """(T, 33, 3) MediaPipe world landmarks (y down) -> (T, 12, 3), y up.

    Landmarks below `min_visibility` become NaN so cleaning treats them as gaps.
    To be checked against real webcam footage in week 5.
    """
    lm = np.asarray(landmarks, dtype=float)
    idx = [MEDIAPIPE_TO_CANONICAL[n] for n in JOINTS]
    out = lm[:, idx].copy()
    if visibility is not None:
        out[np.asarray(visibility)[:, idx] < min_visibility] = np.nan
    out[..., 1] *= -1.0  # y down -> y up
    out[..., 2] *= -1.0  # keep the frame right-handed
    return out


# ---------------------------------------------------------------- cleaning

@dataclass
class CleanReport:
    ok: bool
    missing_fraction: float
    longest_gap: int
    reason: str = ""


def _fill_1d(v: np.ndarray, max_gap: int) -> tuple[np.ndarray, int]:
    """Linearly fill NaN runs no longer than max_gap. Returns (filled, longest gap)."""
    v = v.copy()
    nan = np.isnan(v)
    if not nan.any():
        return v, 0
    if nan.all():
        return v, len(v)
    longest, i, n = 0, 0, len(v)
    good = np.flatnonzero(~nan)
    while i < n:
        if not nan[i]:
            i += 1
            continue
        j = i
        while j < n and nan[j]:
            j += 1
        run = j - i
        longest = max(longest, run)
        if run <= max_gap:
            if i == 0:
                v[i:j] = v[j]
            elif j == n:
                v[i:j] = v[i - 1]
            else:
                v[i:j] = np.interp(np.arange(i, j), good, v[good])
        i = j
    return v, longest


def clean(seq: np.ndarray, fps: float, max_gap_s: float = 0.1,
          max_missing: float = 0.2) -> tuple[np.ndarray, CleanReport]:
    """Fill short gaps per joint; flag the sequence if gaps are long or frequent."""
    seq = np.asarray(seq, dtype=float)
    missing = np.isnan(seq).any(-1)
    frac = float(missing.mean()) if missing.size else 1.0
    max_gap = max(1, int(round(max_gap_s * fps)))
    out = seq.copy()
    longest = 0
    for j in range(seq.shape[1]):
        for c in range(3):
            out[:, j, c], g = _fill_1d(seq[:, j, c], max_gap)
            longest = max(longest, g)
    if len(seq) < 3:
        return out, CleanReport(False, frac, longest, "too few frames")
    if frac > max_missing:
        return out, CleanReport(False, frac, longest, f"{frac:.0%} of joint-frames missing")
    if np.isnan(out).any():
        return out, CleanReport(False, frac, longest, f"gap of {longest} frames exceeds {max_gap}")
    return out, CleanReport(True, frac, longest)


# ---------------------------------------------------------------- normalization

def _mid(seq, a, b):
    return 0.5 * (seq[:, J[a]] + seq[:, J[b]])


def torso_length(seq: np.ndarray) -> float:
    """Median mid-shoulder to mid-hip distance; stable through a squat."""
    d = np.linalg.norm(_mid(seq, "l_shoulder", "r_shoulder") - _mid(seq, "l_hip", "r_hip"), axis=-1)
    return float(np.nanmedian(d))


def normalize(seq: np.ndarray) -> np.ndarray:
    """Centre each frame on the mid-hip, rotate about vertical so the hips lie
    along +x (person faces +z), and divide by torso length."""
    seq = np.asarray(seq, dtype=float)
    centred = seq - _mid(seq, "l_hip", "r_hip")[:, None, :]
    hip_vec = np.nanmedian(seq[:, J["l_hip"]] - seq[:, J["r_hip"]], axis=0)
    theta = np.arctan2(-hip_vec[2], hip_vec[0])   # angle of hip vector in the x-z plane
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    rotated = centred @ rot.T
    scale = torso_length(seq)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("cannot compute torso length")
    return rotated / scale


# ---------------------------------------------------------------- features

def _angle(a, b, c):
    """Angle at b (degrees) for (T, 3) point arrays."""
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _knee_in(seq, side):
    """Frontal-plane (x-y) offset of the knee toward the midline from the hip-ankle line."""
    hip, knee, ankle = seq[:, J[f"{side}_hip"]], seq[:, J[f"{side}_knee"]], seq[:, J[f"{side}_ankle"]]
    dy = hip[:, 1] - ankle[:, 1]
    t = np.where(np.abs(dy) > 1e-9, (knee[:, 1] - ankle[:, 1]) / np.where(dy == 0, 1, dy), 0.5)
    x_line = ankle[:, 0] + t * (hip[:, 0] - ankle[:, 0])
    # left side sits at +x, so inward is -x; right side is the mirror
    return (x_line - knee[:, 0]) if side == "l" else (knee[:, 0] - x_line)


def features(norm_seq: np.ndarray) -> np.ndarray:
    """(T, 12, 3) normalized sequence -> (T, len(FEATURES)) feature trajectories."""
    s = norm_seq
    p = lambda n: s[:, J[n]]  # noqa: E731
    mid_sh = _mid(s, "l_shoulder", "r_shoulder")
    mid_hip = _mid(s, "l_hip", "r_hip")
    torso = mid_sh - mid_hip
    lean = np.degrees(np.arccos(np.clip(torso[:, 1] / np.linalg.norm(torso, axis=-1), -1, 1)))
    depth = mid_hip[:, 1] - 0.5 * (p("l_knee")[:, 1] + p("r_knee")[:, 1])
    return np.stack([
        _angle(p("l_hip"), p("l_knee"), p("l_ankle")),
        _angle(p("r_hip"), p("r_knee"), p("r_ankle")),
        _angle(p("l_shoulder"), p("l_hip"), p("l_knee")),
        _angle(p("r_shoulder"), p("r_hip"), p("r_knee")),
        lean,
        depth,
        _knee_in(s, "l"),
        _knee_in(s, "r"),
    ], axis=-1)


# ---------------------------------------------------------------- resampling

def resample(x: np.ndarray, length: int = 100) -> np.ndarray:
    """Linearly resample along axis 0 to `length` frames (any trailing shape)."""
    x = np.asarray(x, dtype=float)
    src = np.linspace(0.0, 1.0, len(x))
    dst = np.linspace(0.0, 1.0, length)
    flat = x.reshape(len(x), -1)
    out = np.stack([np.interp(dst, src, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((length,) + x.shape[1:])


# ---------------------------------------------------------------- full pipeline

@dataclass
class Processed:
    landmarks: np.ndarray          # (length, 12, 3) normalized
    features: np.ndarray           # (length, len(FEATURES))
    report: CleanReport
    meta: dict = field(default_factory=dict)


def process(seq: np.ndarray, fps: float, length: int = 100, **clean_kw) -> Processed:
    """Canonical (T, 12, 3) sequence -> fixed-length normalized landmarks and features."""
    filled, report = clean(seq, fps, **clean_kw)
    if not report.ok:
        return Processed(np.empty(0), np.empty(0), report)
    norm = normalize(filled)
    feats = features(norm)
    return Processed(resample(norm, length), resample(feats, length), report,
                     {"n_frames": len(seq), "torso_length_m": torso_length(filled)})
