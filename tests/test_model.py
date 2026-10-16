import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import model as tcn  # noqa: E402
from coach.preprocess import FEATURES, JOINTS  # noqa: E402


def toy(n_subj=4, per=8, T=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.1, (n_subj * per * 2, T, 12, 3)).astype(np.float32)
    F = rng.normal(0, 1, (len(X), T, len(FEATURES))).astype(np.float32)
    y = np.tile(np.repeat([0, 1], per), n_subj)
    F[y == 1, :, 0] += 2.0     # incorrect reps carry an obvious signal
    s = np.repeat(np.arange(n_subj), 2 * per)
    return X, F, y, s


def test_mirror_is_its_own_inverse_and_swaps_sides():
    X, F, _, _ = toy()
    Xm, Fm = tcn.mirror(X, F)
    X2, F2 = tcn.mirror(Xm, Fm)
    assert np.allclose(X2, X) and np.allclose(F2, F)
    li, ri = JOINTS.index("l_knee"), JOINTS.index("r_knee")
    assert np.allclose(Xm[:, :, li, 0], -X[:, :, ri, 0])
    assert np.allclose(Fm[:, :, FEATURES.index("knee_angle_l")], F[:, :, FEATURES.index("knee_angle_r")])


def test_input_shapes():
    X, F, _, _ = toy()
    assert tcn.make_inputs(X, F).shape == (len(X), 36 + len(FEATURES), X.shape[1])
    assert tcn.make_inputs(None, F, use_landmarks=False).shape == (len(X), len(FEATURES), X.shape[1])


def test_learns_an_obvious_signal():
    X, F, y, s = toy()
    m = tcn.fit(X, F, y, s, tcn.Config(max_epochs=30))
    Xt, Ft, yt, _ = toy(n_subj=1, seed=1)
    assert (tcn.predict(m, Xt, Ft) == yt).mean() > 0.9
