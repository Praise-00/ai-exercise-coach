"""Cross-source test: models trained on all UI-PRMD reps, applied to the webcam reps.

Usage:
    python scripts/run_webcam.py [--labels data/webcam/labels.csv] [--out results/webcam.json]
        [--views side] [--no-stgcn]

Rows with an overall label (from the rubric) are scored. Rows with boundaries but
no labels are still predicted and listed, so the script also works as a demo.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import model as tcn  # noqa: E402
from coach import rules  # noqa: E402
from coach.evaluate import metrics  # noqa: E402
from coach.preprocess import mediapipe_to_canonical, process  # noqa: E402
from coach.webcam import FAULTS, derive_overall, read_labels  # noqa: E402

FAULT_RULE = {"depth": "insufficient_depth", "lean": "excessive_lean", "knee_in": "knee_in"}


def load_reps(labels, poses, views, a_min_vis=0.0):
    rows, X, F, info = read_labels(labels), [], [], []
    cache = {}
    for r in rows:
        view = r["view"].strip().lower()
        if views and view not in views:
            continue
        if r["clip"] not in cache:
            cache[r["clip"]] = np.load(poses / f"{r['clip']}.npz", allow_pickle=True)
        p = cache[r["clip"]]
        a, b = int(r["start_frame"]), int(r["end_frame"]) + 1
        out = process(mediapipe_to_canonical(p["world"][a:b], p["visibility"][a:b], a_min_vis),
                      fps=float(p["fps"]), length=100)
        if not out.report.ok:
            print(f"  skip {r['clip']} rep {r['rep']}: {out.report.reason}")
            continue
        overall = (r.get("overall") or "").strip().lower() or derive_overall(view, r)
        X.append(out.landmarks)
        F.append(out.features)
        info.append({"participant": r["participant"], "clip": r["clip"], "rep": r["rep"],
                     "view": view, "overall": overall,
                     **{f: (r.get(f) or "").strip().upper() for f in FAULTS}})
    return np.array(X, np.float32), np.array(F, np.float32), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uiprmd", type=Path, default=Path("data/processed/uiprmd_m01.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/webcam/labels.csv"))
    ap.add_argument("--poses", type=Path, default=Path("data/webcam/pose"))
    ap.add_argument("--views", default="side")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-stgcn", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/webcam.json"))
    a = ap.parse_args()

    d = np.load(a.uiprmd, allow_pickle=True)
    Xu, Fu, yu, su = d["X"], d["F"], d["y"], d["subject"]
    Xw, Fw, info = load_reps(a.labels, a.poses, set(a.views.split(",")) if a.views else None)
    print(f"Webcam reps: {len(info)}")

    preds, probs = {}, {}
    rm = rules.fit_tuned(Fu, yu)
    preds["rules_tuned"] = rules.predict(rm, Fw)
    reasons = rules.explain(rm, Fw)
    fires = {n: (rules.summarize(Fw)[k] > rm.thresholds[n]).astype(int) for n, k, _ in rules.RULES}
    p = np.mean([tcn.predict_proba(tcn.fit(Xu, Fu, yu, su, tcn.Config(use_landmarks=False, seed=s)),
                                   Xw, Fw) for s in range(a.seeds)], axis=0)
    probs["tcn_features_only"], preds["tcn_features_only"] = p, (p > 0.5).astype(int)
    if not a.no_stgcn:
        from coach import stgcn
        p = np.mean([stgcn.predict_proba(stgcn.fit(Xu, yu, su, stgcn.Config(seed=s)), Xw)
                     for s in range(a.seeds)], axis=0)
        probs["stgcn"], preds["stgcn"] = p, (p > 0.5).astype(int)

    S = rules.summarize(Fw)
    out = {"n_reps": len(info), "rule_thresholds": rm.thresholds, "reps": [], "scores": {}}
    for i, r in enumerate(info):
        out["reps"].append({**r, "bottom_knee_angle": float(S["bottom_knee_angle"][i]),
                            "max_trunk_lean": float(S["max_trunk_lean"][i]),
                            **{m: int(v[i]) for m, v in preds.items()},
                            **{f"{m}_prob": float(v[i]) for m, v in probs.items()},
                            "rule_reasons": reasons[i]})

    lab = np.array([r["overall"] in ("correct", "incorrect") for r in info])
    y = np.array([int(r["overall"] == "incorrect") for r in info])
    print(f"Labelled reps: {lab.sum()} ({y[lab].sum()} incorrect)")
    if lab.sum():
        for m, v in preds.items():
            s = metrics(y[lab], v[lab])
            out["scores"][m] = s
            print(f"  {m:<18} macro F1 {s['macro_f1']:.3f}  accuracy {s['accuracy']:.3f}  "
                  f"recall correct/incorrect {s['correct']['recall']:.2f}/{s['incorrect']['recall']:.2f}  "
                  f"confusion {s['confusion']}")
        views = np.array([r["view"] for r in info])
        for vw in sorted(set(views)):
            mm = lab & (views == vw)
            for m, v in preds.items():
                sc = metrics(y[mm], v[mm])
                out["scores"][f"{vw}:{m}"] = sc
                print(f"  [{vw}, {mm.sum()} reps, {y[mm].sum()} incorrect] {m:<18} macro F1 {sc['macro_f1']:.3f} "
                      f"acc {sc['accuracy']:.3f} confusion {sc['confusion']}")
        for f in FAULTS:
            v = np.array([r[f] for r in info])
            m = np.isin(v, ["0", "1"])
            if m.sum():
                s = metrics((v[m] == "1").astype(int), fires[FAULT_RULE[f]][m])
                out["scores"][f"rule_{f}"] = s
                print(f"  rule for {f:<8} on {m.sum()} reps with a {f} label: "
                      f"accuracy {s['accuracy']:.3f}, confusion {s['confusion']}")
    print("\nBottom knee angle, median: UI-PRMD correct "
          f"{np.median(rules.summarize(Fu)['bottom_knee_angle'][yu == 0]):.1f}, webcam "
          f"{np.median(S['bottom_knee_angle']):.1f}; max trunk lean UI-PRMD correct "
          f"{np.median(rules.summarize(Fu)['max_trunk_lean'][yu == 0]):.1f}, webcam "
          f"{np.median(S['max_trunk_lean']):.1f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
