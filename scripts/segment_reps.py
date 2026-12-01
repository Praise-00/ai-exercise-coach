"""Suggest repetition boundaries and make review images for labelling.

Usage:
    python scripts/segment_reps.py data/webcam/pose/P01_side.npz [more.npz ...]
        [--labels data/webcam/labels.csv] [--videos data/webcam/videos] [--no-sheets]

For each clip this:
  1. proposes (start, bottom, end) frames for every squat from the hip-height trace,
  2. appends one row per repetition to labels.csv with the fault columns blank,
  3. saves data/webcam/review/<clip>_trace.png (hip height with the proposed reps),
  4. saves data/webcam/review/<clip>_rep<N>.jpg contact sheets (start, descent,
     bottom, ascent, end) with the skeleton drawn, if the video is found.

Then: check the boundaries against the video, fix start_frame / end_frame in
labels.csv if needed, and fill depth / lean / knee_in using docs/rubric.md.
Clips already in labels.csv are skipped unless --force is given (which
replaces that clip's rows).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach.segment import hip_signal, propose  # noqa: E402
from coach.webcam import read_labels, write_labels  # noqa: E402

EDGES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32)]


def trace_plot(sig, fps, reps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(sig)) / fps
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, sig, color="#444", lw=1)
    for k, (s, b, e) in enumerate(reps, 1):
        ax.axvspan(s / fps, e / fps, color="#4c8bf5", alpha=0.15)
        ax.annotate(str(k), (b / fps, sig[b]), ha="center", va="top", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.set_ylabel("hip height (image, up = higher)")
    ax.set_title(f"{path.stem.replace('_trace', '')}: {len(reps)} repetitions proposed")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def contact_sheet(video, image_lm, frames, title, path):
    import cv2
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        pts = image_lm[f, :, :2]
        if np.isfinite(pts).all():
            p = (pts * [w, h]).astype(int)
            for a, b in EDGES:
                cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 220, 0), max(2, w // 300))
        scale = 360 / h
        img = cv2.resize(img, (int(w * scale), 360))
        cv2.putText(img, f"frame {f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(img)
    cap.release()
    if tiles:
        sheet = np.hstack(tiles)
        bar = np.zeros((36, sheet.shape[1], 3), np.uint8)
        cv2.putText(bar, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(path), np.vstack([bar, sheet]))


def find_video(folder, clip):
    for ext in (".mp4", ".mov", ".MOV", ".MP4", ".avi", ".mkv"):
        p = folder / f"{clip}{ext}"
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("poses", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, default=Path("data/webcam/labels.csv"))
    ap.add_argument("--videos", type=Path, default=Path("data/webcam/videos"))
    ap.add_argument("--review", type=Path, default=Path("data/webcam/review"))
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    rows = read_labels(a.labels) if a.labels.exists() else []
    a.review.mkdir(parents=True, exist_ok=True)
    for pose in a.poses:
        clip = pose.stem
        if any(r["clip"] == clip for r in rows):
            if not a.force:
                print(f"{clip}: already in {a.labels}, skipping (use --force to replace)")
                continue
            rows = [r for r in rows if r["clip"] != clip]
        participant, view = clip.split("_", 1)
        d = np.load(pose, allow_pickle=True)
        fps = float(d["fps"])
        sig = hip_signal(d["image"])
        reps = propose(sig, fps)
        print(f"{clip}: {len(reps)} repetitions proposed")
        trace_plot(sig, fps, reps, a.review / f"{clip}_trace.png")
        video = None if a.no_sheets else find_video(a.videos, clip)
        for k, (s, b, e) in enumerate(reps, 1):
            print(f"  rep {k}: frames {s}-{e} ({s / fps:.1f}s to {e / fps:.1f}s), bottom at {b}")
            rows.append({"participant": participant, "view": view.lower().split("-")[0], "clip": clip,
                         "rep": k, "start_frame": s, "end_frame": e})
            if video:
                frames = [s, (s + b) // 2, b, (b + e) // 2, e]
                contact_sheet(video, d["image"], frames, f"{clip} rep {k}",
                              a.review / f"{clip}_rep{k}.jpg")
        if not a.no_sheets and video is None:
            print(f"  (no video found in {a.videos}, so no contact sheets)")
    write_labels(a.labels, rows)
    print(f"\nUpdated {a.labels}. Review images in {a.review}/")


if __name__ == "__main__":
    main()
