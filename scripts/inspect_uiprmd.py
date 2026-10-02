"""Inventory a local copy of UI-PRMD.

Usage:
    python scripts/inspect_uiprmd.py data/ui-prmd [--movement 1] [--csv out.csv]

Walks the folder, parses file names such as m01_s03_e07_positions.txt
(movement, subject, episode), and reports per sensor and data kind:
file counts, columns per frame, implied joint count, sequence lengths,
and correct vs incorrect balance per movement and per subject.

A file counts as "incorrect" if its name contains "_inc" or any folder
in its path contains "incorrect". Everything else counts as "correct".
Check that assumption against the printed sample paths.
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NAME = re.compile(r"m(\d+)_s(\d+)_e(\d+)_([a-z]+)", re.IGNORECASE)


def describe(path: Path, root: Path):
    m = NAME.search(path.stem)
    if not m:
        return None
    rel = path.relative_to(root)
    lowered = str(rel).lower()
    sensor = "kinect" if "kinect" in lowered else "vicon" if "vicon" in lowered else "unknown"
    incorrect = "_inc" in path.stem.lower() or "incorrect" in lowered
    return {
        "path": str(rel),
        "movement": int(m.group(1)),
        "subject": int(m.group(2)),
        "episode": int(m.group(3)),
        "kind": m.group(4).lower(),
        "sensor": sensor,
        "label": "incorrect" if incorrect else "correct",
    }


def load_shape(path: Path):
    """Return (frames, columns), trying comma then whitespace delimiters."""
    for delim in (",", None):
        try:
            arr = np.loadtxt(path, delimiter=delim, ndmin=2)
            return arr.shape
        except ValueError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--movement", type=int, default=1,
                    help="movement number for the detailed report (deep squat is m01)")
    ap.add_argument("--csv", type=Path, help="write the full file inventory here")
    args = ap.parse_args()

    if not args.root.is_dir():
        sys.exit(f"Not a folder: {args.root}")

    rows, skipped = [], []
    for p in sorted(args.root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".txt", ".csv"}:
            continue
        info = describe(p, args.root)
        if info is None:
            skipped.append(str(p.relative_to(args.root)))
            continue
        shape = load_shape(p)
        info["frames"], info["columns"] = shape if shape else (None, None)
        rows.append(info)

    if not rows:
        sys.exit("No files matching m##_s##_e##_<kind> were found. Check the folder you passed.")

    print(f"Files parsed: {len(rows)}   unrecognised text files: {len(skipped)}")
    for s in skipped[:5]:
        print(f"  skipped: {s}")

    print("\n== By sensor / kind / label ==")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["sensor"], r["kind"], r["label"])].append(r)
    for key in sorted(groups):
        g = groups[key]
        cols = Counter(r["columns"] for r in g)
        frames = [r["frames"] for r in g if r["frames"]]
        col_txt = ", ".join(
            f"{c} cols" + (f" ({c // 3} joints x 3)" if c and c % 3 == 0 else "")
            for c in sorted(cols, key=str))
        fr_txt = (f"frames min {min(frames)}, median {int(np.median(frames))}, max {max(frames)}"
                  if frames else "unreadable")
        print(f"{key[0]:8} {key[1]:10} {key[2]:10} n={len(g):4}  {col_txt}  {fr_txt}")
        print(f"         sample: {g[0]['path']}")

    print("\n== Episodes per movement (correct / incorrect), positions files if present ==")
    kinds = {r["kind"] for r in rows}
    kind = "positions" if "positions" in kinds else sorted(kinds)[0]
    for sensor in sorted({r["sensor"] for r in rows}):
        print(f"[{sensor}, {kind}]")
        sel = [r for r in rows if r["sensor"] == sensor and r["kind"] == kind]
        for mv in sorted({r["movement"] for r in sel}):
            c = Counter(r["label"] for r in sel if r["movement"] == mv)
            print(f"  m{mv:02d}: {c['correct']:4} / {c['incorrect']:4}")

    print(f"\n== Movement m{args.movement:02d} per subject (correct / incorrect) ==")
    for sensor in sorted({r["sensor"] for r in rows}):
        sel = [r for r in rows if r["sensor"] == sensor and r["kind"] == kind
               and r["movement"] == args.movement]
        if not sel:
            continue
        print(f"[{sensor}, {kind}]")
        for sub in sorted({r["subject"] for r in sel}):
            c = Counter(r["label"] for r in sel if r["subject"] == sub)
            print(f"  s{sub:02d}: {c['correct']:3} / {c['incorrect']:3}")
        tot = Counter(r["label"] for r in sel)
        n = sum(tot.values())
        print(f"  total: {tot['correct']} / {tot['incorrect']}  "
              f"({100 * tot['incorrect'] / n:.0f}% incorrect, {len({r['subject'] for r in sel})} subjects)")

    print("\nNote: labels here are only correct vs incorrect. Check the dataset's own "
          "documentation for whether incorrect episodes say which fault was performed.")

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nInventory written to {args.csv}")


if __name__ == "__main__":
    main()
