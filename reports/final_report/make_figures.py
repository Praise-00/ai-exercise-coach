"""Figures for the final report and slides. Reads results/*.json and data/processed/uiprmd_m01.npz."""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from coach import rules  # noqa: E402

RES = os.path.join(ROOT, "results")
BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f9e74", "#1f2933", "#6b6a63", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9a998f",
                     "axes.labelcolor": INK, "xtick.color": "#3d3d3a", "ytick.color": "#3d3d3a"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- per participant
r = load("uiprmd_rules.json")["rules_tuned"]
t = load("uiprmd_tcn.json")["tcn_features_only"]
st = load("uiprmd_stgcn.json")
series = [("Angle rules (tuned)", [f["macro_f1"] for f in r["folds"]], BLUE),
          ("TCN, 8 features", t["per_participant_f1_seed_mean"], ORANGE)]
if st:
    series.append(("ST-GCN", st["per_participant_f1_seed_mean"], GREEN))
labels = [f"s{f['subject']:02d}" for f in r["folds"]]
x = np.arange(len(labels))
w = 0.8 / len(series)
fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=220)
for k, (name, vals, c) in enumerate(series):
    ax.bar(x + (k - (len(series) - 1) / 2) * (w + 0.01), vals, w, color=c, label=name, zorder=3)
ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=4)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro F1")
ax.set_xlabel("Held-out participant")
style(ax)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_participants.png"))
plt.close(fig)

# ---------------------------------------------------------------- summary bars
rows = [("Rules, fixed", load("uiprmd_rules.json")["rules_fixed"]["fold_macro_f1_mean"], BLUE),
        ("Rules, tuned", r["fold_macro_f1_mean"], BLUE),
        ("TCN, 8 features", float(np.mean(t["per_participant_f1_seed_mean"])), ORANGE),
        ("TCN, + joints", float(np.mean(load("uiprmd_tcn.json")["tcn_landmarks_and_features"]
                                        ["per_participant_f1_seed_mean"])), ORANGE)]
if st:
    rows.append(("ST-GCN", float(np.mean(st["per_participant_f1_seed_mean"])), GREEN))
fig, ax = plt.subplots(figsize=(6.0, 2.6), dpi=220)
y = np.arange(len(rows))[::-1]
ax.barh(y, [v for _, v, _ in rows], 0.6, color=[c for _, _, c in rows], zorder=3)
for yi, (_, v, _) in zip(y, rows):
    ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(y, [n for n, _, _ in rows])
ax.set_xlim(0, 1)
ax.set_xlabel("Mean macro F1 over the 10 held-out participants")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_summary.png"))
plt.close(fig)

# ---------------------------------------------------------------- feature distribution
d = np.load(os.path.join(ROOT, "data", "processed", "uiprmd_m01.npz"), allow_pickle=True)
S = rules.summarize(d["F"])
yy = d["y"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), dpi=220)
for ax, key, lab in ((axes[0], "bottom_knee_angle", "Bottom knee angle (degrees)"),
                     (axes[1], "max_trunk_lean", "Maximum trunk lean (degrees)")):
    v = S[key]
    bins = np.linspace(v.min(), v.max(), 22)
    ax.hist(v[yy == 0], bins, color=BLUE, alpha=0.75, label="correct", zorder=3)
    ax.hist(v[yy == 1], bins, color=ORANGE, alpha=0.65, label="incorrect", zorder=3)
    ax.set_xlabel(lab)
    style(ax)
axes[0].set_ylabel("Repetitions")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_features.png"))
plt.close(fig)

# ---------------------------------------------------------------- pipeline diagram
steps = ["Video or\nmotion capture", "Pose:\nMediaPipe\nor Vicon", "12 joints,\nnormalized",
         "8 features\nper frame", "Rules, TCN\nor ST-GCN", "Correct or\nincorrect,\nwith reason"]
fig, ax = plt.subplots(figsize=(7.2, 1.25), dpi=220)
ax.set_xlim(0, len(steps))
ax.set_ylim(0, 1)
ax.axis("off")
for i, s in enumerate(steps):
    ax.add_patch(FancyBboxPatch((i + 0.06, 0.15), 0.78, 0.7, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="#eef4fc" if i != 4 else "#fdf0e9", ec=BLUE if i != 4 else ORANGE, lw=1))
    ax.text(i + 0.45, 0.5, s, ha="center", va="center", fontsize=7.2, color=INK)
    if i < len(steps) - 1:
        ax.annotate("", (i + 1.05, 0.5), (i + 0.85, 0.5), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(HERE, "fig_pipeline.png"))
plt.close(fig)

# ---------------------------------------------------------------- webcam vs UI-PRMD distribution
wc = load("webcam.json")
if wc:
    fig, ax = plt.subplots(figsize=(6.0, 2.4), dpi=220)
    k = S["bottom_knee_angle"]
    ax.scatter(k[yy == 0], S["max_trunk_lean"][yy == 0], s=10, c=BLUE, alpha=0.6, label="UI-PRMD correct", zorder=3)
    ax.scatter(k[yy == 1], S["max_trunk_lean"][yy == 1], s=10, c=ORANGE, alpha=0.6, label="UI-PRMD incorrect", zorder=3)
    wk = [rp["bottom_knee_angle"] for rp in wc["reps"]]
    wl = [rp["max_trunk_lean"] for rp in wc["reps"]]
    ax.scatter(wk, wl, s=26, marker="D", facecolor="white", edgecolor=INK, lw=1, label="Webcam reps", zorder=4)
    ax.set_xlabel("Bottom knee angle (degrees)")
    ax.set_ylabel("Max trunk lean (deg)")
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_webcam.png"))
    plt.close(fig)
print("figures written")
