"""Leave-one-participant-out evaluation of the rule-based baseline.

Usage:
    python scripts/run_baseline.py data/processed/uiprmd_m01.npz [--out results/uiprmd_rules.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import rules  # noqa: E402
from coach.evaluate import format_report, run_lopo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/uiprmd_rules.json"))
    a = ap.parse_args()

    d = np.load(a.data, allow_pickle=True)
    F, y, subj = d["F"], d["y"], d["subject"]
    print(f"{len(y)} reps, {len(np.unique(subj))} participants, "
          f"{(y == 1).sum()} incorrect. Source: {d['source']}\n")

    results = {}
    for name, fit in (("rules_tuned", rules.fit_tuned), ("rules_fixed", rules.fit_fixed)):
        r = run_lopo(F, y, subj, fit, rules.predict)
        print(format_report(name, r))
        if name == "rules_tuned":
            th = {k: [m.thresholds[k] for m in r["models"]] for k in r["models"][0].thresholds}
            print("  thresholds chosen per fold (min / median / max, inf = rule switched off):")
            for k, v in th.items():
                v = np.array(v)
                print(f"    {k:<20} {v.min():7.2f} / {np.median(v):7.2f} / {v.max():7.2f}"
                      f"   off in {int(np.isinf(v).sum())} of {len(v)} folds")
        print()
        r["thresholds_per_fold"] = [m.thresholds for m in r.pop("models")]
        results[name] = r

    # Which rule explains the errors it catches, using thresholds fit on everyone
    full = rules.fit_tuned(F, y)
    reasons = rules.explain(full, F)
    counts = {n: 0 for n, _, _ in rules.RULES}
    for rs, label in zip(reasons, y):
        if label == 1:
            for rn, _, msg in rules.RULES:
                if any(r.startswith(msg) for r in rs):
                    counts[rn] += 1
    print("Rule fired on incorrect reps (thresholds fit on all data, descriptive only):")
    for k, v in counts.items():
        print(f"  {k:<20} {v} of {(y == 1).sum()}")
    results["descriptive_rule_counts_all_data"] = counts

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
