"""Extract MediaPipe pose landmarks from one or more videos.

Usage:
    python scripts/extract_pose.py data/webcam/videos/*.mp4 [--out data/webcam/pose] [--model full]

Clips must be named <participant>_<view>, for example P01_side.mp4 or P03_front.mov.
Writes data/webcam/pose/<clip>.npz and prints how many frames had a person detected.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach.video import ensure_model, extract, extract_legacy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/webcam/pose"))
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    ap.add_argument("--force", action="store_true", help="redo clips that already have a pose file")
    a = ap.parse_args()

    import mediapipe as mp
    legacy = hasattr(mp, "solutions")   # MediaPipe <= 0.10.14 bundles the models
    model = None if legacy else ensure_model(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    for v in a.videos:
        dest = a.out / f"{v.stem}.npz"
        if dest.exists() and not a.force:
            print(f"{v.name}: already extracted, skipping (use --force to redo)")
            continue
        if "_" not in v.stem:
            print(f"{v.name}: name should look like P01_side; skipping")
            continue
        print(f"{v.name}: extracting ...")
        d = extract_legacy(v) if legacy else extract(v, model)
        np.savez_compressed(dest, **d)
        det = d["detected"]
        print(f"  {len(det)} frames at {float(d['fps']):.1f} fps, person found in "
              f"{det.mean():.0%}; saved {dest}")
        if det.mean() < 0.9:
            print("  WARNING: person missing in over 10% of frames; check framing and lighting")


if __name__ == "__main__":
    main()
