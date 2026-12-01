import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coach import stgcn  # noqa: E402
from coach.preprocess import JOINTS  # noqa: E402


def test_partition_rows_sum_to_one_and_split_by_direction():
    A = stgcn.spatial_partition()
    assert A.shape == (3, 12, 12)
    assert np.allclose(A.sum((0, 2)), 1)
    k, h = JOINTS.index("l_knee"), JOINTS.index("l_hip")
    assert A[1, k, h] > 0 and A[2, h, k] > 0      # knee -> hip is centripetal


def test_forward_shape():
    net = stgcn.STGCN()
    x = torch.randn(4, 6, 100, 12)
    assert net(x).shape == (4,)


def test_learns_an_obvious_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.1, (64, 40, 12, 3)).astype(np.float32)
    y = np.tile([0, 1], 32)
    X[y == 1, :, JOINTS.index("l_knee"), 1] += 1.0
    X[y == 1, :, JOINTS.index("r_knee"), 1] += 1.0
    s = np.repeat(np.arange(4), 16)
    m = stgcn.fit(X, y, s, stgcn.Config(max_epochs=25))
    assert (stgcn.predict(m, X) == y).mean() > 0.9
