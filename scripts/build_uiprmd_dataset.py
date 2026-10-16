"""Build the preprocessed UI-PRMD deep squat dataset.

Usage:
    python scripts/build_uiprmd_dataset.py data/ui-prmd data/processed/uiprmd_m01.npz

Prints rejected repetitions and a per-feature summary (correct vs incorrect,
median of each repetition's extreme value) as a sanity check.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach.uiprmd import build  # noqa: E402

# Which extreme of each feature matters during a squat
EXTREME = {"knee_angle": np.min, "hip_angle": np.min, "trunk_lean": np.max,
           "depth": np.min, "knee_in": np.max}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--movement", type=int, default=1)
    ap.add_argument("--length", type=int, default=100)
    a = ap.parse_args()

    d = build(a.root, a.movement, a.length)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)

    y = d["y"]
    print(f"Saved {a.out}: {len(y)} reps ({(y == 0).sum()} correct, {(y == 1).sum()} incorrect), "
          f"{len(set(d['subject']))} subjects, X {d['X'].shape}, F {d['F'].shape}")
    print(f"Rejected: {len(d['rejected'])}")
    for r in d["rejected"]:
        print("  ", r)
    print("\nPer-rep extreme value, median across reps   correct   incorrect")
    for k, name in enumerate(d["features"]):
        fn = next(f for p, f in EXTREME.items() if name.startswith(p))
        v = fn(d["F"][:, :, k], axis=1)
        print(f"  {fn.__name__}({name}){'':<{24 - len(name) - len(fn.__name__)}}"
              f"{np.median(v[y == 0]):9.2f} {np.median(v[y == 1]):11.2f}")


if __name__ == "__main__":
    main()
