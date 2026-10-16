"""Leave-one-participant-out evaluation and metrics (numpy only).

Any method plugs in through two functions:
    fit(F_train, y_train, subjects_train) -> model
    predict(model, F_test) -> predictions (0 = correct, 1 = incorrect)

The held-out participant is never seen by fit, so every threshold, scaler or
hyperparameter is chosen from the other participants only.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

CLASSES = (0, 1)
CLASS_NAMES = ("correct", "incorrect")


def lopo_splits(subjects: np.ndarray):
    """Yield (held_out_subject, train_idx, test_idx), one fold per participant."""
    subjects = np.asarray(subjects)
    for s in np.unique(subjects):
        yield int(s), np.flatnonzero(subjects != s), np.flatnonzero(subjects == s)


def confusion(y_true, y_pred) -> np.ndarray:
    """2x2 matrix, rows = true class, columns = predicted class."""
    m = np.zeros((2, 2), dtype=int)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        m[int(t), int(p)] += 1
    return m


def metrics(y_true, y_pred) -> dict:
    cm = confusion(y_true, y_pred)
    out, f1s = {}, []
    for c, name in zip(CLASSES, CLASS_NAMES):
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c, :].sum() if cm[c, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1)}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    out["accuracy"] = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    out["confusion"] = cm.tolist()
    return out


def run_lopo(F: np.ndarray, y: np.ndarray, subjects: np.ndarray,
             fit: Callable, predict: Callable) -> dict:
    """Run every fold; report per-fold metrics, pooled metrics and timing."""
    y = np.asarray(y)
    pred_all = np.full(len(y), -1)
    folds, models = [], []
    fit_s = pred_s = 0.0
    for s, tr, te in lopo_splits(subjects):
        t0 = time.perf_counter()
        model = fit(F[tr], y[tr], np.asarray(subjects)[tr])
        t1 = time.perf_counter()
        p = np.asarray(predict(model, F[te]))
        t2 = time.perf_counter()
        fit_s += t1 - t0
        pred_s += t2 - t1
        pred_all[te] = p
        folds.append({"subject": s, **metrics(y[te], p)})
        models.append(model)
    fold_f1 = np.array([f["macro_f1"] for f in folds])
    return {
        "pooled": metrics(y, pred_all),
        "fold_macro_f1_mean": float(fold_f1.mean()),
        "fold_macro_f1_std": float(fold_f1.std(ddof=1)) if len(fold_f1) > 1 else 0.0,
        "folds": folds,
        "predictions": pred_all.tolist(),
        "fit_seconds_total": fit_s,
        "predict_ms_per_rep": 1000 * pred_s / len(y),
        "models": models,
    }


def format_report(name: str, r: dict) -> str:
    p = r["pooled"]
    cm = p["confusion"]
    lines = [
        f"== {name} ==",
        f"Macro F1 per fold: {r['fold_macro_f1_mean']:.3f} +/- {r['fold_macro_f1_std']:.3f}   "
        f"pooled: {p['macro_f1']:.3f}   accuracy: {p['accuracy']:.3f}",
        f"  correct:   precision {p['correct']['precision']:.3f}  recall {p['correct']['recall']:.3f}",
        f"  incorrect: precision {p['incorrect']['precision']:.3f}  recall {p['incorrect']['recall']:.3f}",
        "  confusion (rows true, cols predicted):",
        f"               correct  incorrect",
        f"    correct    {cm[0][0]:7d}  {cm[0][1]:9d}",
        f"    incorrect  {cm[1][0]:7d}  {cm[1][1]:9d}",
        "  per participant macro F1: " + "  ".join(
            f"s{f['subject']:02d} {f['macro_f1']:.2f}" for f in r["folds"]),
        f"  prediction time: {r['predict_ms_per_rep']:.3f} ms per repetition",
    ]
    return "\n".join(lines)
