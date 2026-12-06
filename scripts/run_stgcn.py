"""Leave-one-participant-out evaluation of the compact ST-GCN, compared with the rules and TCN.

Usage:
    python scripts/run_stgcn.py data/processed/uiprmd_m01.npz [--seeds 3] [--out results/uiprmd_stgcn.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coach import stgcn  # noqa: E402
from coach.evaluate import format_report, run_lopo  # noqa: E402
from run_tcn import wilcoxon_exact  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results/uiprmd_stgcn.json"))
    a = ap.parse_args()

    d = np.load(a.data, allow_pickle=True)
    X, y, subj = d["X"], d["y"], d["subject"]
    idx = np.arange(len(y))[:, None]
    runs, t0 = [], time.perf_counter()
    for seed in range(a.seeds):
        cfg = stgcn.Config(seed=seed)
        r = run_lopo(idx, y, subj,
                     lambda I, yt, st: stgcn.fit(X[I[:, 0]], yt, st, cfg),
                     lambda m, I: stgcn.predict(m, X[I[:, 0]]))
        r["epochs_per_fold"] = [m.epochs for m in r.pop("models")]
        runs.append(r)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        (a.out.parent / (a.out.stem + "_partial.json")).write_text(json.dumps(runs, default=float))
        print(f"seed {seed}: pooled macro F1 {r['pooled']['macro_f1']:.3f}, "
              f"per participant {r['fold_macro_f1_mean']:.3f}  ({time.perf_counter() - t0:.0f} s)",
              flush=True)
    print(format_report("stgcn (seed 0)", runs[0]))
    f1 = np.array([r["pooled"]["macro_f1"] for r in runs])
    fold = np.array([[f["macro_f1"] for f in r["folds"]] for r in runs])
    out = {"runs": runs, "pooled_macro_f1_mean": float(f1.mean()),
           "pooled_macro_f1_sd": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
           "per_participant_f1_seed_mean": fold.mean(0).tolist(),
           "summed_confusion": np.sum([r["pooled"]["confusion"] for r in runs], 0).tolist()}
    print(f"across {a.seeds} seeds: pooled {f1.mean():.3f} +/- {out['pooled_macro_f1_sd']:.3f}, "
          f"per participant {fold.mean():.3f}, epochs median "
          f"{np.median([e for r in runs for e in r['epochs_per_fold']]):.0f}")

    res = Path(__file__).resolve().parents[1] / "results"
    rules = json.load(open(res / "uiprmd_rules.json"))["rules_tuned"]
    tcn = json.load(open(res / "uiprmd_tcn.json"))["tcn_features_only"]
    rule_f = np.array([f["macro_f1"] for f in rules["folds"]])
    tcn_f = np.array(tcn["per_participant_f1_seed_mean"])
    st_f = fold.mean(0)
    for name, other in (("rules_tuned", rule_f), ("tcn_features_only", tcn_f)):
        diff = st_f - other
        p = wilcoxon_exact(diff)
        print(f"ST-GCN vs {name}: mean difference {diff.mean():+.3f}, better for "
              f"{int((diff > 0).sum())} of 10, exact Wilcoxon p = {p:.3f}")
        out[f"paired_vs_{name}"] = {"diff": diff.tolist(), "wilcoxon_p": p}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
