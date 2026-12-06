"""Turn annotated webcam repetitions into a dataset matching the UI-PRMD format.

Inputs:
    data/webcam/pose/<clip>.npz   from scripts/extract_pose.py
    data/webcam/labels.csv        one row per repetition (see docs/rubric.md)

Label values per fault: 0, 1, U (uncertain) or blank (not assessable from
that view). Faults assessable per view follow the rubric: side view gives
depth and lean, front view gives knee_in.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .preprocess import FEATURES, JOINTS, mediapipe_to_canonical, process

LABEL_COLUMNS = ["participant", "view", "clip", "rep", "start_frame", "end_frame",
                 "depth", "lean", "knee_in", "phase", "overall", "annotator", "notes"]
FAULTS = ["depth", "lean", "knee_in"]
VIEW_FAULTS = {"side": ["depth", "lean"], "front": ["knee_in"]}


def derive_overall(view: str, row: dict) -> str:
    """Rubric rule: incorrect if any assessable fault is 1; uncertain if none is 1
    and any is U; correct if all assessable faults are 0; otherwise unlabelled."""
    vals = [str(row.get(f, "")).strip().upper() for f in VIEW_FAULTS.get(view, [])]
    if not vals or any(v == "" for v in vals):
        return "unlabelled" if "1" not in vals else "incorrect"
    if "1" in vals:
        return "incorrect"
    if "U" in vals:
        return "uncertain"
    return "correct"


def read_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_labels(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LABEL_COLUMNS})


def _fault_value(v: str) -> int:
    v = str(v).strip().upper()
    return {"0": 0, "1": 1}.get(v, -1)       # -1 = uncertain or not assessable


def build(labels_csv: Path, pose_dir: Path, length: int = 100,
          min_visibility: float = 0.5) -> dict:
    rows = read_labels(labels_csv)
    cache: dict[str, dict] = {}
    X, F, y, subj, views, faults, ids = [], [], [], [], [], [], []
    skipped = []
    codes = sorted({r["participant"] for r in rows})
    code_to_int = {c: i + 1 for i, c in enumerate(codes)}
    for r in rows:
        rid = f"{r['clip']}#{r['rep']}"
        view = r["view"].strip().lower()
        overall = (r.get("overall") or "").strip().lower() or derive_overall(view, r)
        if overall not in ("correct", "incorrect"):
            skipped.append(f"{rid}: {overall}")
            continue
        if r["clip"] not in cache:
            cache[r["clip"]] = dict(np.load(pose_dir / f"{r['clip']}.npz", allow_pickle=True))
        p = cache[r["clip"]]
        a, b = int(r["start_frame"]), int(r["end_frame"]) + 1
        seq = mediapipe_to_canonical(p["world"][a:b], p["visibility"][a:b], min_visibility)
        out = process(seq, fps=float(p["fps"]), length=length)
        if not out.report.ok:
            skipped.append(f"{rid}: {out.report.reason}")
            continue
        X.append(out.landmarks)
        F.append(out.features)
        y.append(int(overall == "incorrect"))
        subj.append(code_to_int[r["participant"]])
        views.append(view)
        faults.append([_fault_value(r.get(f, "")) for f in FAULTS])
        ids.append(rid)
    if not X:
        raise ValueError("no usable labelled repetitions; skipped: " + "; ".join(skipped))
    return {
        "X": np.stack(X).astype(np.float32), "F": np.stack(F).astype(np.float32),
        "y": np.array(y), "subject": np.array(subj), "view": np.array(views),
        "faults": np.array(faults), "fault_names": np.array(FAULTS),
        "rep_id": np.array(ids), "participants": np.array(codes),
        "joints": np.array(JOINTS), "features": np.array(FEATURES),
        "skipped": np.array(skipped, dtype=object),
        "source": np.array("webcam, MediaPipe Pose Landmarker world landmarks"),
    }
