"""Draw Figure 1 (per-participant macro F1, rules vs TCN) from results/*.json."""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
r = json.load(open(os.path.join(ROOT, "results", "uiprmd_rules.json")))["rules_tuned"]
t = json.load(open(os.path.join(ROOT, "results", "uiprmd_tcn.json")))["tcn_features_only"]
rules = [f["macro_f1"] for f in r["folds"]]
tcn = t["per_participant_f1_seed_mean"]
labels = [f"s{f['subject']:02d}" for f in r["folds"]]
x, w = np.arange(len(labels)), 0.38
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(6.6, 2.6), dpi=200)
ax.bar(x - w / 2 - 0.01, rules, w, color="#2a78d6", label="Angle rules (tuned)", zorder=3)
ax.bar(x + w / 2 + 0.01, tcn, w, color="#eb6834", label="TCN, features only (mean of 5 seeds)", zorder=3)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro F1")
ax.set_xlabel("Held-out participant")
ax.yaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#9a998f")
ax.axhline(1 / 3, color="#6b6a63", lw=0.8, ls=(0, (3, 3)), zorder=4)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_participants.png"))
