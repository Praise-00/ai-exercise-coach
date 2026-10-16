"""Load UI-PRMD segmented Vicon repetitions and build a fixed-length dataset.

Only the Vicon positions are used: they are absolute marker coordinates.
The Kinect positions are stored relative to each parent joint and would need
forward kinematics through an undocumented skeleton, so they are out of scope.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .preprocess import FEATURES, JOINTS, process, vicon_to_canonical

VICON_FPS = 100.0
_NAME = re.compile(r"m(\d+)_s(\d+)_e(\d+)_positions(_inc)?\.txt$", re.IGNORECASE)


@dataclass
class Rep:
    path: Path
    movement: int
    subject: int
    episode: int
    incorrect: bool


def find_vicon_reps(root: Path, movement: int = 1) -> list[Rep]:
    """Find Vicon position files for one movement anywhere under root."""
    reps = []
    for p in sorted(Path(root).rglob("*.txt")):
        if "vicon" not in str(p).lower() or "positions" not in p.parent.name.lower():
            continue
        m = _NAME.search(p.name)
        if m and int(m.group(1)) == movement:
            reps.append(Rep(p, movement, int(m.group(2)), int(m.group(3)), bool(m.group(4))))
    return reps


def build(root: Path, movement: int = 1, length: int = 100) -> dict:
    reps = find_vicon_reps(root, movement)
    if not reps:
        raise FileNotFoundError(f"No Vicon position files for m{movement:02d} under {root}")
    X, F, y, subj, ep, nfr, rejected = [], [], [], [], [], [], []
    for r in reps:
        raw = np.loadtxt(r.path, delimiter=",", ndmin=2)
        out = process(vicon_to_canonical(raw), fps=VICON_FPS, length=length)
        if not out.report.ok:
            rejected.append(f"{r.path.name}: {out.report.reason}")
            continue
        X.append(out.landmarks)
        F.append(out.features)
        y.append(int(r.incorrect))
        subj.append(r.subject)
        ep.append(r.episode)
        nfr.append(out.meta["n_frames"])
    return {
        "X": np.stack(X).astype(np.float32),          # (N, length, 12, 3)
        "F": np.stack(F).astype(np.float32),          # (N, length, n_features)
        "y": np.array(y, dtype=np.int64),             # 1 = incorrect
        "subject": np.array(subj, dtype=np.int64),
        "episode": np.array(ep, dtype=np.int64),
        "n_frames": np.array(nfr, dtype=np.int64),
        "joints": np.array(JOINTS),
        "features": np.array(FEATURES),
        "rejected": np.array(rejected, dtype=object),
        "source": np.array(f"UI-PRMD Vicon positions, m{movement:02d}, {VICON_FPS:.0f} Hz"),
    }
