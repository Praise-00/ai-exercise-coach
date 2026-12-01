"""Write small review videos with the frame number, proposed rep and skeleton drawn on.

Usage:
    python scripts/make_review_videos.py [--labels data/webcam/labels.csv] [--out data/webcam/labelling_videos]

Pause the video at the start and end of each squat and read the frame number
from the top-left corner to fill start_frame / end_frame in labels.csv.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach.webcam import read_labels  # noqa: E402

EDGES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/webcam/labels.csv"))
    ap.add_argument("--videos", type=Path, default=Path("data/webcam/videos"))
    ap.add_argument("--poses", type=Path, default=Path("data/webcam/pose"))
    ap.add_argument("--out", type=Path, default=Path("data/webcam/labelling_videos"))
    ap.add_argument("--height", type=int, default=640)
    a = ap.parse_args()
    rows = read_labels(a.labels)
    a.out.mkdir(parents=True, exist_ok=True)
    for clip in sorted({r["clip"] for r in rows}):
        reps = [(int(r["rep"]), int(r["start_frame"]), int(r["end_frame"])) for r in rows
                if r["clip"] == clip]
        vid = next(a.videos.glob(f"{clip}.*"))
        lm = np.load(a.poses / f"{clip}.npz")["image"]
        cap = cv2.VideoCapture(str(vid))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w0, h0 = int(cap.get(3)), int(cap.get(4))
        W = int(w0 * a.height / h0) // 2 * 2
        out = cv2.VideoWriter(str(a.out / f"{clip}_review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (W, a.height))
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.resize(img, (W, a.height))
            p = lm[i, :, :2] if i < len(lm) else None
            if p is not None and np.isfinite(p).all():
                q = (p * [W, a.height]).astype(int)
                for s, e in EDGES:
                    cv2.line(img, tuple(q[s]), tuple(q[e]), (0, 220, 0), 2)
            cur = [k for k, s, e in reps if s <= i <= e]
            cv2.rectangle(img, (0, 0), (W, 56), (0, 0, 0), -1)
            cv2.putText(img, f"frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            txt = f"proposed rep {cur[0]}" if cur else "between reps"
            cv2.putText(img, txt, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (80, 200, 255) if cur else (180, 180, 180), 2)
            out.write(img)
            i += 1
        out.release()
        cap.release()
        print(f"{clip}: {i} frames -> {a.out / (clip + '_review.mp4')}")


if __name__ == "__main__":
    main()
