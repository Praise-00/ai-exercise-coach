"""Compact ST-GCN (Yan et al., 2018) on the 12-joint skeleton.

Follows the original design at a much smaller size, because each fold has
only about 180 training repetitions:
  - spatial graph convolution with the "spatial configuration" partition
    (root, centripetal and centrifugal neighbours relative to the mid-hip),
  - temporal convolution over each joint's sequence,
  - learnable edge-importance weights, residual connections,
  - global average pooling over time and joints into one output.

Inputs per joint and frame: normalized x, y, z and their frame-to-frame
velocity (6 channels). Training reuses the TCN procedure: mirror
augmentation, input noise, epoch count chosen on held-back training
participants, then retraining on all training participants.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import mirror
from .preprocess import JOINTS

J = {n: i for i, n in enumerate(JOINTS)}
EDGES = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_hip", "r_hip"), ("l_hip", "l_knee"), ("r_hip", "r_knee"),
         ("l_knee", "l_ankle"), ("r_knee", "r_ankle"), ("l_ankle", "l_heel"),
         ("r_ankle", "r_heel"), ("l_ankle", "l_toe"), ("r_ankle", "r_toe"),
         ("l_heel", "l_toe"), ("r_heel", "r_toe")]


def _hop_distance(n, edges):
    adj = np.zeros((n, n), bool)
    for a, b in edges:
        adj[a, b] = adj[b, a] = True
    dist = np.full((n, n), np.inf)
    for s in range(n):
        dist[s, s], frontier, d = 0, [s], 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in np.flatnonzero(adj[u]):
                    if dist[s, v] == np.inf:
                        dist[s, v] = d
                        nxt.append(v)
            frontier = nxt
    return dist


def spatial_partition() -> np.ndarray:
    """(3, V, V) adjacency: self, closer to centre, further from centre."""
    n = len(JOINTS)
    edges = [(J[a], J[b]) for a, b in EDGES]
    hop = _hop_distance(n, edges)
    # distance of each joint from the centre (mid-hip = both hips at distance 0)
    centre = np.minimum(hop[J["l_hip"]], hop[J["r_hip"]])
    A = np.zeros((3, n, n), np.float32)
    for i in range(n):
        for j in range(n):
            if hop[i, j] == 0:
                A[0, i, j] = 1
            elif hop[i, j] == 1:
                if centre[j] < centre[i]:
                    A[1, i, j] = 1
                elif centre[j] > centre[i]:
                    A[2, i, j] = 1
                else:
                    A[0, i, j] = 1
    # normalize each partition by the in-degree of the full graph
    deg = A.sum((0, 2))
    return A / np.maximum(deg, 1)[None, :, None]


class STBlock(nn.Module):
    def __init__(self, cin, cout, A, kt=9, stride=1, dropout=0.3, residual=True):
        super().__init__()
        self.register_buffer("A", torch.as_tensor(A))
        self.importance = nn.Parameter(torch.ones_like(self.A))
        K = A.shape[0]
        self.gcn = nn.Conv2d(cin, cout * K, 1)
        self.K, self.cout = K, cout
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, (kt, 1), (stride, 1), ((kt - 1) // 2, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout))
        if not residual:
            self.res = lambda x: 0
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU()

    def forward(self, x):                      # x: (N, C, T, V)
        n, _, t, v = x.shape
        h = self.gcn(x).view(n, self.K, self.cout, t, v)
        h = torch.einsum("nkctv,kvw->nctw", h, self.A * self.importance)
        return self.relu(self.tcn(h) + self.res(x))


class STGCN(nn.Module):
    def __init__(self, cin=6, widths=(16, 32, 32), dropout=0.3):
        super().__init__()
        A = spatial_partition()
        self.data_bn = nn.BatchNorm1d(cin * len(JOINTS))
        blocks, c = [], cin
        for i, w in enumerate(widths):
            blocks.append(STBlock(c, w, A, stride=2 if i == 1 else 1, dropout=dropout,
                                  residual=i > 0))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):                      # (N, C, T, V)
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t))
        x = x.view(n, v, c, t).permute(0, 2, 3, 1)
        h = self.blocks(x)
        return self.head(h.mean((2, 3))).squeeze(1)


def make_inputs(X: np.ndarray) -> np.ndarray:
    """(N, T, V, 3) normalized landmarks -> (N, 6, T, V) positions and velocities."""
    vel = np.diff(X, axis=1, prepend=X[:, :1])
    return np.concatenate([X, vel], axis=3).transpose(0, 3, 1, 2).astype(np.float32)


@dataclass
class Config:
    widths: tuple = (16, 32, 32)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 80
    noise_std: float = 0.05
    n_val_subjects: int = 2
    seed: int = 0


@dataclass
class STGCNModel:
    net: STGCN
    cfg: Config
    epochs: int


def _train(Z, y, cfg, epochs, Zval=None, yval=None):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = STGCN(Z.shape[1], cfg.widths, cfg.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    Zt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
    sd = Zt.std((0, 2, 3), keepdim=True)
    val = []
    for _ in range(epochs):
        net.train()
        order = rng.permutation(len(Zt))
        for i in range(0, len(order), cfg.batch_size):
            b = order[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            xb = Zt[b] + cfg.noise_std * sd * torch.randn_like(Zt[b])
            opt.zero_grad()
            lossf(net(xb), yt[b]).backward()
            opt.step()
        if Zval is not None:
            net.eval()
            with torch.no_grad():
                val.append(float(lossf(net(torch.from_numpy(Zval)),
                                       torch.from_numpy(yval.astype(np.float32)))))
    return net, val


def fit(X, y, subjects, cfg: Config = Config()) -> STGCNModel:
    Xm, _ = mirror(X, np.zeros(X.shape[:2] + (8,), np.float32))
    rng = np.random.default_rng(cfg.seed)
    uniq = np.unique(subjects)
    val_subj = rng.choice(uniq, size=min(cfg.n_val_subjects, len(uniq) - 1), replace=False)
    va = np.isin(subjects, val_subj)
    tr = ~va
    Ztr = make_inputs(np.concatenate([X[tr], Xm[tr]]))
    ytr = np.concatenate([y[tr], y[tr]])
    _, val = _train(Ztr, ytr, cfg, cfg.max_epochs, make_inputs(X[va]), y[va])
    smooth = np.convolve(val, np.ones(5) / 5, mode="valid")
    epochs = int(np.argmin(smooth)) + 5
    Zall = make_inputs(np.concatenate([X, Xm]))
    net, _ = _train(Zall, np.concatenate([y, y]), cfg, epochs)
    return STGCNModel(net.eval(), cfg, epochs)


def predict_proba(model: STGCNModel, X) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model.net(torch.from_numpy(make_inputs(X)))).numpy()


def predict(model: STGCNModel, X, threshold: float = 0.5) -> np.ndarray:
    return (predict_proba(model, X) > threshold).astype(int)
