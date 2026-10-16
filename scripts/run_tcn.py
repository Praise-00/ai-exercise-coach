"""Leave-one-participant-out evaluation of the temporal model, compared with the rules.

Usage:
    python scripts/run_tcn.py data/processed/uiprmd_m01.npz [--seeds 5] [--out results/uiprmd_tcn.json]

Runs the TCN with several random seeds (each seed is a full 10-fold run), an
ablation that sees only the 8 feature trajectories, and the tuned rules on
identical splits. Reports a paired comparison per participant.
"""
import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import model as tcn  # noqa: E402
from coach import rules  # noqa: E402
from coach.evaluate import format_report, run_lopo  # noqa: E402


def wilcoxon_exact(d):
    """Two-sided exact Wilcoxon signed-rank p-value for paired differences d."""
    d = np.asarray([x for x in d if abs(x) > 1e-12])
    if len(d) == 0:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    # average ranks for ties
    for v in np.unique(np.abs(d)):
        m = np.abs(d) == v
        ranks[m] = ranks[m].mean()
    w = ranks[d > 0].sum()
    total = ranks.sum()
    stats = [sum(r for r, s in zip(ranks, signs) if s) for signs in product((0, 1), repeat=len(d))]
    stats = np.array(stats)
    return float(np.mean(np.abs(stats - total / 2) >= abs(w - total / 2) - 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/uiprmd_tcn.json"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = np.load(a.data, allow_pickle=True)
    X, F, y, subj = d["X"], d["F"], d["y"], d["subject"]
    idx = np.arange(len(y))[:, None]   # run_lopo slices this; we look X and F up by index
    out = {}

    def tcn_runner(cfg):
        fit = lambda I, yt, st: tcn.fit(X[I[:, 0]], F[I[:, 0]], yt, st, cfg)  # noqa: E731
        pred = lambda m, I: tcn.predict(m, X[I[:, 0]], F[I[:, 0]])           # noqa: E731
        return run_lopo(idx, y, subj, fit, pred)

    variants = {"tcn_landmarks_and_features": True, "tcn_features_only": False}
    for name, use_lm in variants.items():
        runs = []
        t0 = time.perf_counter()
        for seed in range(a.seeds):
            r = tcn_runner(tcn.Config(use_landmarks=use_lm, seed=seed))
            r["epochs_per_fold"] = [m.epochs for m in r.pop("models")]
            runs.append(r)
        f1 = np.array([r["pooled"]["macro_f1"] for r in runs])
        fold = np.array([[f["macro_f1"] for f in r["folds"]] for r in runs])   # seeds x folds
        print(format_report(f"{name} (seed 0)", runs[0]))
        print(f"  across {a.seeds} seeds: pooled macro F1 {f1.mean():.3f} +/- {f1.std(ddof=1):.3f}, "
              f"per-participant mean {fold.mean():.3f}; epochs chosen "
              f"{np.median([e for r in runs for e in r['epochs_per_fold']]):.0f} (median); "
              f"{time.perf_counter() - t0:.0f} s total\n")
        out[name] = {"runs": runs, "pooled_macro_f1_mean": float(f1.mean()),
                     "pooled_macro_f1_sd": float(f1.std(ddof=1)),
                     "per_participant_f1_seed_mean": fold.mean(0).tolist()}

    r = run_lopo(F, y, subj, rules.fit_tuned, rules.predict)
    r.pop("models")
    out["rules_tuned"] = r
    rule_fold = np.array([f["macro_f1"] for f in r["folds"]])
    print(format_report("rules_tuned (same splits)", r), "\n")

    print("Paired per-participant macro F1 (TCN averaged over seeds) vs tuned rules:")
    subjects = [f["subject"] for f in r["folds"]]
    for name in variants:
        t = np.array(out[name]["per_participant_f1_seed_mean"])
        diff = t - rule_fold
        p = wilcoxon_exact(diff)
        print(f"  {name}: mean difference {diff.mean():+.3f}, better for {int((diff > 0).sum())} "
              f"of {len(diff)} participants, exact Wilcoxon p = {p:.3f}")
        print("    " + "  ".join(f"s{s:02d} {v:+.2f}" for s, v in zip(subjects, diff)))
        out[name]["paired_vs_rules"] = {"diff": diff.tolist(), "wilcoxon_p": p}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
