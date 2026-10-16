import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import preprocess as pp  # noqa: E402
from coach.preprocess import FEATURES, J  # noqa: E402

FI = {n: i for i, n in enumerate(FEATURES)}


def standing_pose(knee_bend_deg=0.0, lean_deg=0.0):
    """A simple canonical pose (metres, y up, facing +z, left hip at +x)."""
    p = np.zeros((12, 3))
    hw, shin, thigh, torso = 0.15, 0.45, 0.45, 0.5
    for side, sx in (("l", hw), ("r", -hw)):
        p[J[f"{side}_ankle"]] = [sx, 0.08, 0.0]
        p[J[f"{side}_heel"]] = [sx, 0.02, -0.05]
        p[J[f"{side}_toe"]] = [sx, 0.02, 0.15]
        b = np.radians(knee_bend_deg)
        knee = p[J[f"{side}_ankle"]] + [0, shin * np.cos(b / 2), shin * np.sin(b / 2)]
        p[J[f"{side}_knee"]] = knee
        p[J[f"{side}_hip"]] = knee + [0, thigh * np.cos(b / 2), -thigh * np.sin(b / 2)]
    mid_hip = 0.5 * (p[J["l_hip"]] + p[J["r_hip"]])
    l = np.radians(lean_deg)
    for side, sx in (("l", 0.2), ("r", -0.2)):
        p[J[f"{side}_shoulder"]] = mid_hip + [sx, torso * np.cos(l), torso * np.sin(l)]
    return p


def rot_y(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def test_straight_leg_angles():
    seq = standing_pose()[None]
    f = pp.features(pp.normalize(seq))[0]
    assert f[FI["knee_angle_l"]] == pytest.approx(180, abs=1e-6)
    assert f[FI["trunk_lean"]] == pytest.approx(0, abs=1e-6)


def test_knee_bend_and_lean_are_recovered():
    seq = standing_pose(knee_bend_deg=90, lean_deg=30)[None]
    f = pp.features(pp.normalize(seq))[0]
    assert f[FI["knee_angle_l"]] == pytest.approx(90, abs=1e-6)
    assert f[FI["knee_angle_r"]] == pytest.approx(90, abs=1e-6)
    assert f[FI["trunk_lean"]] == pytest.approx(30, abs=1e-6)


def test_features_invariant_to_heading_translation_and_scale():
    seq = np.stack([standing_pose(b, l) for b, l in [(0, 0), (60, 15), (100, 35)]])
    base = pp.features(pp.normalize(seq))
    moved = (seq @ rot_y(73).T) * 1.7 + np.array([3.0, 0.0, -2.0])
    assert np.allclose(pp.features(pp.normalize(moved)), base, atol=1e-9)
    assert np.allclose(pp.normalize(moved), pp.normalize(seq), atol=1e-9)


def test_normalized_faces_plus_z_with_left_hip_plus_x():
    seq = standing_pose()[None] @ rot_y(140).T
    n = pp.normalize(seq)[0]
    assert n[J["l_hip"], 0] > 0 > n[J["r_hip"], 0]
    assert n[J["l_toe"], 2] > n[J["l_heel"], 2]


def test_knee_in_sign():
    p = standing_pose(knee_bend_deg=60)
    p[J["l_knee"], 0] -= 0.05  # left knee toward midline
    p[J["r_knee"], 0] += 0.05  # right knee toward midline
    f = pp.features(pp.normalize(p[None]))[0]
    assert f[FI["knee_in_l"]] > 0 and f[FI["knee_in_r"]] > 0


def test_short_gap_filled_long_gap_rejected():
    seq = np.repeat(standing_pose()[None], 50, axis=0)
    short = seq.copy()
    short[10:12, J["l_knee"]] = np.nan
    filled, rep = pp.clean(short, fps=30)          # max gap = 3 frames
    assert rep.ok and not np.isnan(filled).any()
    long = seq.copy()
    long[10:20, J["l_knee"]] = np.nan
    _, rep = pp.clean(long, fps=30)
    assert not rep.ok and "gap" in rep.reason


def test_resample_endpoints_and_shape():
    x = np.linspace(0, 1, 37)[:, None, None] * np.ones((37, 12, 3))
    r = pp.resample(x, 100)
    assert r.shape == (100, 12, 3)
    assert r[0, 0, 0] == 0 and r[-1, 0, 0] == pytest.approx(1)


def test_vicon_mapping_axes_and_dropped_markers():
    raw = np.zeros((2, 39, 3))
    for i, m in enumerate(pp.VICON_MARKERS):
        left = m.startswith("L")
        raw[:, i] = [100.0, 150.0 if left else -150.0, 1000.0 if "SHO" in m else 500.0]
    raw[1, pp.VICON_MARKERS.index("LKNE")] = 0  # dropped marker
    c = pp.vicon_to_canonical(raw.reshape(2, -1))
    assert c[0, J["l_shoulder"], 1] == pytest.approx(1.0)        # z up -> y, mm -> m
    assert np.isnan(c[1, J["l_knee"]]).all()
    n = pp.normalize(c[:1])
    assert n[0, J["l_hip"], 0] > 0
