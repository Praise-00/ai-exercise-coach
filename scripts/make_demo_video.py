"""Make a short demo video: the depth rule judging each squat in a phone clip.

Usage:
    python scripts/make_demo_video.py --clip P01_side --last-frame 420 --out demo.mp4

Left: the video with the MediaPipe skeleton. Right: the live knee angle against
the rule's limit, and a verdict per rep compared with the manual label.
Rep boundaries and labels come from data/webcam/labels.csv; per-rep bottom knee
angles and the limit come from results/webcam.json (the same numbers as the report).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coach import preprocess as pp  # noqa: E402
from coach.webcam import read_labels  # noqa: E402

W, H, VW = 1280, 720, 405
INK, PAPER, MUTED, LINE = (20, 33, 61), (251, 251, 248), (90, 100, 120), (213, 218, 226)
BLUE, ORANGE, GREEN, RED = (31, 99, 184), (235, 104, 52), (31, 140, 100), (196, 60, 50)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
EDGES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32)]


def font(w, s):
    return ImageFont.truetype(FONT.format(w), s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="P01_side")
    ap.add_argument("--last-frame", type=int, default=420)
    ap.add_argument("--out", type=Path, default=Path("demo.mp4"))
    a = ap.parse_args()

    pose = np.load(ROOT / f"data/webcam/pose/{a.clip}.npz", allow_pickle=True)
    fps = float(pose["fps"])
    wc = json.load(open(ROOT / "results/webcam.json"))
    limit = wc["rule_thresholds"]["insufficient_depth"]
    angle_by_rep = {int(r["rep"]): r["bottom_knee_angle"] for r in wc["reps"] if r["clip"] == a.clip}
    reps = [r for r in read_labels(ROOT / "data/webcam/labels.csv") if r["clip"] == a.clip]
    reps = [(int(r["rep"]), int(r["start_frame"]), int(r["end_frame"]), r["depth"].strip().upper())
            for r in reps if int(r["start_frame"]) <= a.last_frame and int(r["rep"]) in angle_by_rep]

    seq = pp.mediapipe_to_canonical(pose["world"], pose["visibility"], 0.0)
    filled, _ = pp.clean(seq, fps)
    knee = pp.features(pp.normalize(filled))[:, :2].mean(1)
    knee = np.convolve(np.pad(knee, 2, mode="edge"), np.ones(5) / 5, mode="valid")

    vid = next((ROOT / "data/webcam/videos").glob(f"{a.clip}.*"))
    cap = cv2.VideoCapture(str(vid))
    tmp = Path(tempfile.mkdtemp())
    f_title, f_big, f_mid, f_small, f_tiny = font("Bold", 30), font("Bold", 64), font("SemiBold", 24), \
        font("Regular", 21), font("Regular", 17)

    def panel(i):
        img = Image.new("RGB", (W - VW, H), PAPER)
        d = ImageDraw.Draw(img)
        x0 = 48
        d.text((x0, 36), "LIVE DEMO · PHONE VIDEO, SIDE VIEW", font=f_tiny, fill=BLUE)
        d.text((x0, 60), "Depth rule, trained on lab data", font=f_title, fill=INK)
        # live knee angle
        k = float(knee[min(i, len(knee) - 1)])
        d.text((x0, 120), "Knee angle now", font=f_small, fill=MUTED)
        d.text((x0, 146), f"{k:.0f}°", font=f_big, fill=INK)
        bx, by, bw, bh = x0 + 190, 168, 560, 26
        lo, hi = 60, 180
        d.rounded_rectangle((bx, by, bx + bw, by + bh), 6, fill=(238, 241, 245))
        fx = bx + bw * (min(max(k, lo), hi) - lo) / (hi - lo)
        d.rounded_rectangle((bx, by, fx, by + bh), 6, fill=BLUE if k <= limit else (160, 180, 210))
        lx = bx + bw * (limit - lo) / (hi - lo)
        d.line((lx, by - 10, lx, by + bh + 10), fill=ORANGE, width=3)
        d.text((lx - 30, by - 34), f"limit {limit:.0f}°", font=f_tiny, fill=ORANGE)
        d.text((bx, by + bh + 12), "deeper", font=f_tiny, fill=MUTED)
        d.text((bx + bw - 70, by + bh + 12), "standing", font=f_tiny, fill=MUTED)
        d.text((x0, 252), "The squat counts as deep enough if the knee bends below the limit at the bottom.",
               font=f_tiny, fill=MUTED)
        # rep list
        d.line((x0, 290, W - VW - 48, 290), fill=LINE, width=2)
        heads = [("Rep", 0), ("Bottom angle", 70), ("Rule says", 250), ("My label", 470), ("", 650)]
        for t, dx in heads:
            d.text((x0 + dx, 302), t, font=f_tiny, fill=MUTED)
        y = 334
        agree = total = 0
        for rep, s, e, lab in reps:
            if i < s:
                break
            if i <= e:
                d.text((x0, y), f"{rep}", font=f_mid, fill=INK)
                d.text((x0 + 70, y), "squatting…", font=f_small, fill=MUTED)
                y += 40
                break
            ang = angle_by_rep[rep]
            shallow = ang > limit
            d.text((x0, y), f"{rep}", font=f_mid, fill=INK)
            d.text((x0 + 70, y + 2), f"{ang:.0f}°", font=f_small, fill=INK)
            d.text((x0 + 250, y + 2), "Not deep enough" if shallow else "Deep enough", font=f_small,
                   fill=RED if shallow else GREEN)
            labtxt = {"1": "Not deep enough", "0": "Deep enough"}.get(lab, "Unsure (skipped)")
            d.text((x0 + 470, y + 2), labtxt, font=f_small, fill=INK if lab in "01" else MUTED)
            if lab in ("0", "1"):
                ok = (lab == "1") == shallow
                agree += ok
                total += 1
                d.text((x0 + 650, y + 2), "✓ agree" if ok else "✗ missed", font=f_small,
                       fill=GREEN if ok else RED)
            y += 40
        if total:
            d.text((x0, H - 56), f"Agreement so far: {agree} of {total} rep{'s' if total != 1 else ''}.  Across all 25 side-view reps: 88%.",
                   font=f_small, fill=INK)
        return img

    i = 0
    while i <= a.last_frame:
        ok, frame = cap.read()
        if not ok:
            break
        h0, w0 = frame.shape[:2]
        pts = pose["image"][i, :, :2] if i < len(pose["image"]) else None
        if pts is not None and np.isfinite(pts).all():
            p = (pts * [w0, h0]).astype(int)
            for s, e in EDGES:
                cv2.line(frame, tuple(p[s]), tuple(p[e]), (80, 220, 80), max(3, w0 // 160))
            for j in (23, 24, 25, 26, 27, 28):
                cv2.circle(frame, tuple(p[j]), max(5, w0 // 110), (255, 255, 255), -1)
        frame = cv2.resize(frame, (VW, H))
        canvas = Image.new("RGB", (W, H), PAPER)
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 0))
        canvas.paste(panel(i), (VW, 0))
        canvas.save(tmp / f"f{i:05d}.png")
        i += 1
    cap.release()
    last = tmp / f"f{i - 1:05d}.png"
    for k in range(int(3 * fps)):          # hold the final table for 3 seconds
        (tmp / f"f{i + k:05d}.png").write_bytes(last.read_bytes())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.3f}", "-i", str(tmp / "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(a.out)], check=True)
    print(a.out, i, "frames")


if __name__ == "__main__":
    main()
