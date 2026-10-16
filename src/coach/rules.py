"""Rule-based baseline: one interpretable threshold per form fault.

Each repetition is summarized by three numbers taken from its feature
trajectories (see preprocess.FEATURES):

    bottom_knee_angle  smallest knee angle, averaged over both legs
                       (large = the person did not go low enough)
    max_trunk_lean     largest torso angle from vertical
    max_knee_in        largest inward knee offset on either side

A repetition is incorrect if any enabled rule fires:

    insufficient depth     bottom_knee_angle > t_depth
    excessive lean         max_trunk_lean   > t_lean
    inward knee movement   max_knee_in      > t_knee_in

`fit_tuned` picks the thresholds that maximize macro F1 on the training
participants only; a rule can also be switched off (threshold = inf).
`fit_fixed` uses textbook thresholds with no tuning, as a reference point.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .preprocess import FEATURES

_FI = {n: i for i, n in enumerate(FEATURES)}

RULES = [
    # name,                 summary key,          fault message
    ("insufficient_depth", "bottom_knee_angle", "did not squat deep enough"),
    ("excessive_lean", "max_trunk_lean", "leaned the torso too far forward"),
    ("knee_in", "max_knee_in", "knees moved inward"),
]

# Textbook reference: thighs parallel ~ knee angle 90 deg; UI-PRMD defines
# incorrect as trunk flexion > 30 deg. No knee-in threshold is standard here.
FIXED_THRESHOLDS = {"insufficient_depth": 90.0, "excessive_lean": 30.0, "knee_in": np.inf}


def summarize(F: np.ndarray) -> dict[str, np.ndarray]:
    """(N, T, n_features) trajectories -> per-repetition summary values."""
    F = np.asarray(F)
    knee = 0.5 * (F[:, :, _FI["knee_angle_l"]].min(1) + F[:, :, _FI["knee_angle_r"]].min(1))
    lean = F[:, :, _FI["trunk_lean"]].max(1)
    kin = np.maximum(F[:, :, _FI["knee_in_l"]].max(1), F[:, :, _FI["knee_in_r"]].max(1))
    return {"bottom_knee_angle": knee, "max_trunk_lean": lean, "max_knee_in": kin}


@dataclass
class RuleModel:
    thresholds: dict[str, float]
    train_macro_f1: float = float("nan")
    meta: dict = field(default_factory=dict)


def _fires(S: dict, thresholds: dict) -> np.ndarray:
    """(N, n_rules) boolean array of which rules fire."""
    return np.stack([S[key] > thresholds[name] for name, key, _ in RULES], axis=1)


def predict(model: RuleModel, F: np.ndarray) -> np.ndarray:
    return _fires(summarize(F), model.thresholds).any(1).astype(int)


def explain(model: RuleModel, F: np.ndarray) -> list[list[str]]:
    """Human-readable reasons for each repetition (empty list = looks correct)."""
    S = summarize(F)
    fires = _fires(S, model.thresholds)
    out = []
    for i in range(len(fires)):
        reasons = []
        for k, (name, key, msg) in enumerate(RULES):
            if fires[i, k]:
                reasons.append(f"{msg} ({key.replace('_', ' ')} {S[key][i]:.2f}, "
                               f"limit {model.thresholds[name]:.2f})")
        out.append(reasons)
    return out


def _macro_f1(y, p):
    f1 = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1))


def fit_tuned(F, y, subjects=None, n_candidates: int = 19) -> RuleModel:
    """Grid search over per-rule thresholds (training quantiles 5%..95%, or off)."""
    y = np.asarray(y)
    S = summarize(F)
    qs = np.linspace(0.05, 0.95, n_candidates)
    cands = [np.append(np.unique(np.quantile(S[key], qs)), np.inf) for _, key, _ in RULES]
    fires = [S[key][None, :] > c[:, None] for (_, key, _), c in zip(RULES, cands)]
    best, best_f1 = None, -1.0
    for idx in product(*(range(len(c)) for c in cands)):
        p = (fires[0][idx[0]] | fires[1][idx[1]] | fires[2][idx[2]]).astype(int)
        f1 = _macro_f1(y, p)
        if f1 > best_f1 + 1e-12:
            best_f1, best = f1, idx
    th = {name: float(c[i]) for (name, _, _), c, i in zip(RULES, cands, best)}
    return RuleModel(th, best_f1)


def fit_fixed(F=None, y=None, subjects=None) -> RuleModel:
    model = RuleModel(dict(FIXED_THRESHOLDS))
    if F is not None and y is not None:
        model.train_macro_f1 = _macro_f1(np.asarray(y), predict(model, F))
    return model
