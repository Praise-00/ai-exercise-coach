"""Build the webcam dataset from labelled repetitions.

Usage:
    python scripts/build_webcam_dataset.py [--labels data/webcam/labels.csv]
        [--poses data/webcam/pose] [--out data/processed/webcam.npz]

Output has the same X / F / y / subject arrays as the UI-PRMD file, plus
`view` and per-fault labels (`faults`: 1, 0, or -1 for uncertain or not
assessable from that view).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach.webcam import FAULTS, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/webcam/labels.csv"))
    ap.add_argument("--poses", type=Path, default=Path("data/webcam/pose"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/webcam.npz"))
    a = ap.parse_args()

    d = build(a.labels, a.poses)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    y, v = d["y"], d["view"]
    print(f"Saved {a.out}: {len(y)} reps from {len(d['participants'])} participants")
    for view in sorted(set(v)):
        m = v == view
        print(f"  {view}: {(y[m] == 0).sum()} correct, {(y[m] == 1).sum()} incorrect")
    for k, f in enumerate(FAULTS):
        c = Counter(d["faults"][:, k].tolist())
        print(f"  {f}: present {c.get(1, 0)}, absent {c.get(0, 0)}, uncertain or n/a {c.get(-1, 0)}")
    print(f"Skipped {len(d['skipped'])}:")
    for s in d["skipped"]:
        print("  ", s)


if __name__ == "__main__":
    main()
