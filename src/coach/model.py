"""Small temporal convolutional network (TCN) for repetition-level correctness.

Input per frame: the 12 normalized landmarks (36 values) and the 8 feature
trajectories, i.e. the same pose information the rule baseline is built from.

Training never touches the held-out participant. Inside each outer fold,
two training participants are held back to pick the number of epochs;
the model is then retrained on all training participants for that long.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .preprocess import FEATURES, JOINTS

# ---------------------------------------------------------------- inputs

_SWAP_J = [JOINTS.index(n.replace("l_", "#").replace("r_", "l_").replace("#", "r_")) for n in JOINTS]
_SWAP_F = [FEATURES.index(n[:-2] + {"_l": "_r", "_r": "_l"}[n[-2:]]) if n[-2:] in ("_l", "_r")
           else i for i, n in enumerate(FEATURES)]


def make_inputs(X: np.ndarray | None, F: np.ndarray, use_landmarks: bool = True) -> np.ndarray:
    """(N, T, 12, 3) and (N, T, 8) -> (N, channels, T)."""
    parts = [F]
    if use_landmarks:
        parts.insert(0, X.reshape(X.shape[0], X.shape[1], -1))
    return np.concatenate(parts, axis=2).transpose(0, 2, 1).astype(np.float32)


def mirror(X: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-right mirror: swap sides and flip x. Correctness is unchanged."""
    Xm = X[:, :, _SWAP_J].copy()
    Xm[..., 0] *= -1
    return Xm, F[:, :, _SWAP_F].copy()


# ---------------------------------------------------------------- network

class Block(nn.Module):
    def __init__(self, cin, cout, k, dilation, dropout):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(cout, cout, k, padding=pad, dilation=dilation), nn.BatchNorm1d(cout), nn.ReLU(),
        )
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class TCN(nn.Module):
    def __init__(self, cin, width=32, k=5, dilations=(1, 2, 4), dropout=0.3):
        super().__init__()
        layers, c = [], cin
        for d in dilations:
            layers.append(Block(c, width, k, d, dropout))
            c = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, 1))

    def forward(self, x):                      # x: (N, C, T)
        h = self.body(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(h).squeeze(1)         # logit, >0 means incorrect


# ---------------------------------------------------------------- training

@dataclass
class Config:
    use_landmarks: bool = True
    width: int = 32
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 120
    noise_std: float = 0.05     # in standardized units
    n_val_subjects: int = 2
    seed: int = 0


@dataclass
class TCNModel:
    net: TCN
    mean: np.ndarray
    std: np.ndarray
    cfg: Config
    epochs: int


def _standardize_stats(Z):
    mean = Z.mean(axis=(0, 2), keepdims=True)
    std = Z.std(axis=(0, 2), keepdims=True) + 1e-6
    return mean, std


def _train(Z, y, cfg: Config, epochs: int, Zval=None, yval=None):
    """Train for `epochs`; if validation data is given, return per-epoch val loss too."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = TCN(Z.shape[1], cfg.width, dropout=cfg.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    Zt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
    val_losses = []
    for _ in range(epochs):
        net.train()
        order = rng.permutation(len(Zt))
        for i in range(0, len(order), cfg.batch_size):
            b = order[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            xb = Zt[b] + cfg.noise_std * torch.randn_like(Zt[b])
            opt.zero_grad()
            lossf(net(xb), yt[b]).backward()
            opt.step()
        if Zval is not None:
            net.eval()
            with torch.no_grad():
                val_losses.append(float(lossf(net(torch.from_numpy(Zval)),
                                              torch.from_numpy(yval.astype(np.float32)))))
    return net, val_losses


def fit(X, F, y, subjects, cfg: Config = Config()) -> TCNModel:
    """Fit on training participants only (X, F, y, subjects are the training fold)."""
    Xa, Fa = mirror(X, F)
    rng = np.random.default_rng(cfg.seed)
    uniq = np.unique(subjects)
    val_subj = rng.choice(uniq, size=min(cfg.n_val_subjects, len(uniq) - 1), replace=False)
    va = np.isin(subjects, val_subj)
    tr = ~va

    def inputs(idx, augment):
        Z = make_inputs(X[idx], F[idx], cfg.use_landmarks)
        yy = y[idx]
        if augment:
            Z = np.concatenate([Z, make_inputs(Xa[idx], Fa[idx], cfg.use_landmarks)])
            yy = np.concatenate([yy, yy])
        return Z, yy

    # 1) choose epochs on inner validation participants
    Ztr, ytr = inputs(tr, True)
    mean, std = _standardize_stats(Ztr)
    Zva, yva = inputs(va, False)
    _, val = _train((Ztr - mean) / std, ytr, cfg, cfg.max_epochs, (Zva - mean) / std, yva)
    smooth = np.convolve(val, np.ones(5) / 5, mode="valid")   # less noisy epoch choice
    epochs = int(np.argmin(smooth)) + 5

    # 2) retrain on every training participant for that many epochs
    Zall, yall = inputs(np.ones(len(y), bool), True)
    mean, std = _standardize_stats(Zall)
    net, _ = _train((Zall - mean) / std, yall, cfg, epochs)
    return TCNModel(net.eval(), mean, std, cfg, epochs)


def predict_proba(model: TCNModel, X, F) -> np.ndarray:
    Z = (make_inputs(X, F, model.cfg.use_landmarks) - model.mean) / model.std
    with torch.no_grad():
        return torch.sigmoid(model.net(torch.from_numpy(Z.astype(np.float32)))).numpy()


def predict(model: TCNModel, X, F, threshold: float = 0.5) -> np.ndarray:
    return (predict_proba(model, X, F) > threshold).astype(int)
