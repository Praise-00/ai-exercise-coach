import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import evaluate as ev  # noqa: E402
from coach import rules  # noqa: E402
from coach.preprocess import FEATURES  # noqa: E402

FI = {n: i for i, n in enumerate(FEATURES)}


def fake_data(n_subj=5, per=10, seed=0):
    """Correct reps bend the knee to ~70 deg; incorrect reps stop at ~100 deg."""
    rng = np.random.default_rng(seed)
    F, y, s = [], [], []
    t = np.linspace(0, 1, 50)
    for subj in range(n_subj):
        for label in (0, 1):
            for _ in range(per):
                bottom = (100 if label else 70) + rng.normal(0, 4)
                f = np.zeros((50, len(FEATURES)))
                knee = 180 - (180 - bottom) * np.sin(np.pi * t)
                f[:, FI["knee_angle_l"]] = f[:, FI["knee_angle_r"]] = knee
                f[:, FI["trunk_lean"]] = 20 + rng.normal(0, 2)
                f[:, FI["knee_in_l"]] = f[:, FI["knee_in_r"]] = rng.normal(0, 0.01)
                F.append(f)
                y.append(label)
                s.append(subj)
    return np.array(F), np.array(y), np.array(s)


def test_metrics_known_values():
    m = ev.metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["confusion"] == [[1, 1], [0, 2]]
    assert m["incorrect"]["precision"] == 2 / 3
    assert m["correct"]["recall"] == 0.5


def test_lopo_never_trains_on_test_subject():
    F, y, s = fake_data()
    seen = []

    def fit(Ft, yt, st):
        seen.append(set(st.tolist()))
        return None

    for held, tr, te in ev.lopo_splits(s):
        assert held not in set(s[tr]) and set(s[te]) == {held}
    ev.run_lopo(F, y, s, fit, lambda m, X: np.zeros(len(X), int))
    assert all(len(x) == 4 for x in seen)


def test_tuned_rules_separate_depth_and_switch_off_noise():
    F, y, s = fake_data()
    r = ev.run_lopo(F, y, s, rules.fit_tuned, rules.predict)
    assert r["pooled"]["macro_f1"] > 0.95
    m = rules.fit_tuned(F, y)
    assert 75 < m.thresholds["insufficient_depth"] < 95


def test_explanations_name_the_fault():
    F, y, _ = fake_data(n_subj=1, per=2)
    m = rules.fit_fixed()
    reasons = rules.explain(m, F)
    assert reasons[0] == [] and "deep enough" in reasons[-1][0]
