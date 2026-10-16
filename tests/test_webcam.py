import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import segment, webcam  # noqa: E402
from coach.preprocess import mediapipe_to_canonical, J  # noqa: E402


def squat_trace(n_reps=5, fps=30, rep_s=2.5, pause_s=1.0, noise=0.003, seed=0):
    """Mid-hip image y: 0.5 standing, 0.65 at the bottom (y grows downward)."""
    rng = np.random.default_rng(seed)
    parts, truth, t = [np.full(int(pause_s * fps), 0.5)], [], int(pause_s * fps)
    for _ in range(n_reps):
        n = int(rep_s * fps)
        parts.append(0.5 + 0.15 * np.sin(np.linspace(0, np.pi, n)))
        truth.append((t, t + n // 2, t + n - 1))
        t += n
        p = int(pause_s * fps)
        parts.append(np.full(p, 0.5))
        t += p
    sig = np.concatenate(parts)
    return sig + rng.normal(0, noise, len(sig)), truth


def test_propose_finds_each_squat():
    sig, truth = squat_trace()
    reps = segment.propose(sig, fps=30)
    assert len(reps) == len(truth)
    for (s, b, e), (ts, tb, te) in zip(reps, truth):
        assert abs(b - tb) <= 5
        assert ts - 10 <= s <= tb and tb <= e <= te + 10


def test_propose_back_to_back_reps_without_pause():
    sig, truth = squat_trace(pause_s=0.0)
    reps = segment.propose(np.concatenate([np.full(30, 0.5), sig, np.full(30, 0.5)]), fps=30)
    assert len(reps) == len(truth)
    assert all(reps[i][2] <= reps[i + 1][0] for i in range(len(reps) - 1))


def test_hip_signal_fills_gaps():
    lm = np.zeros((10, 33, 3))
    lm[:, 23, 1] = lm[:, 24, 1] = np.linspace(0, 1, 10)
    lm[4, 23] = np.nan
    s = segment.hip_signal(lm)
    assert np.isfinite(s).all() and abs(s[4] - 4 / 9) < 1e-9


def test_derive_overall_follows_rubric():
    d = webcam.derive_overall
    assert d("side", {"depth": "0", "lean": "0"}) == "correct"
    assert d("side", {"depth": "1", "lean": "0"}) == "incorrect"
    assert d("side", {"depth": "U", "lean": "0"}) == "uncertain"
    assert d("side", {"depth": "", "lean": "0"}) == "unlabelled"
    assert d("front", {"knee_in": "1"}) == "incorrect"
    assert d("front", {"knee_in": "0", "depth": "1"}) == "correct"   # depth not judged from the front


def test_mediapipe_mapping_flips_to_y_up_and_masks_low_visibility():
    lm = np.zeros((1, 33, 3))
    lm[0, 11, 1] = -0.5    # shoulder above hips: negative y in MediaPipe (y down)
    vis = np.ones((1, 33))
    vis[0, 25] = 0.1       # left knee barely visible
    c = mediapipe_to_canonical(lm, vis)
    assert c[0, J["l_shoulder"], 1] == 0.5
    assert np.isnan(c[0, J["l_knee"]]).all()


def test_build_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    T = 120
    world = np.zeros((T, 33, 3))
    side = {11: 0.18, 12: -0.18, 23: 0.1, 24: -0.1, 25: 0.1, 26: -0.1, 27: 0.1, 28: -0.1,
            29: 0.1, 30: -0.1, 31: 0.1, 32: -0.1}
    height = {11: -0.5, 12: -0.5, 23: 0, 24: 0, 25: 0.45, 26: 0.45, 27: 0.85, 28: 0.85,
              29: 0.9, 30: 0.9, 31: 0.9, 32: 0.9}
    bend = np.sin(np.linspace(0, np.pi, T))
    for i, x in side.items():
        world[:, i, 0] = x
        world[:, i, 1] = height[i]
        if i in (25, 26):
            world[:, i, 2] = -0.25 * bend          # knees travel forward
        if i in (27, 28, 29, 30, 31, 32):
            world[:, i, 1] = height[i] - 0.3 * bend  # feet rise relative to hips as hips drop
    world += rng.normal(0, 1e-3, world.shape)
    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()
    np.savez(pose_dir / "P01_side.npz", world=world, image=world, visibility=np.ones((T, 33)),
             detected=np.ones(T, bool), fps=np.float32(30))
    rows = [
        {"participant": "P01", "view": "side", "clip": "P01_side", "rep": 1, "start_frame": 0,
         "end_frame": 59, "depth": "0", "lean": "0"},
        {"participant": "P01", "view": "side", "clip": "P01_side", "rep": 2, "start_frame": 60,
         "end_frame": 119, "depth": "1", "lean": "0"},
        {"participant": "P01", "view": "side", "clip": "P01_side", "rep": 3, "start_frame": 0,
         "end_frame": 119, "depth": "U", "lean": "0"},
    ]
    webcam.write_labels(tmp_path / "labels.csv", rows)
    d = webcam.build(tmp_path / "labels.csv", pose_dir, length=50)
    assert d["X"].shape == (2, 50, 12, 3) and d["F"].shape[0] == 2
    assert d["y"].tolist() == [0, 1]
    assert d["faults"][1].tolist() == [1, 0, -1]
    assert len(d["skipped"]) == 1 and "uncertain" in d["skipped"][0]
