# ROC curves and score histograms on the test sets. Also checks the numbers against models/results.json.
import json
from common import OUT, scores
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
d = np.load("data/features.npz")
test = np.where(d["split"] == "test")[0]
lab = d["y"][test]; ds = d["dataset"][test]
P = scores(test)


def eer(l, s):
    f, t, _ = roc_curve(l, s); n = 1 - t; i = np.argmin(np.abs(n - f)); return (f[i] + n[i]) / 2


ref = json.load(open("models/results.json"))
ok = True
for name in P:
    key = "fused" if name == "average" else name
    for k in ("for", "tts", "clone"):
        m = ds == k
        acc = float(((P[name][m] > 0.5) == lab[m]).mean()); e = float(eer(lab[m], P[name][m]))
        same = abs(acc - ref[key][k]["accuracy"]) < 1e-3 and abs(e - ref[key][k]["eer"]) < 1e-3
        ok &= same
        print(f"{name:8s} {k:5s} acc {acc:.4f} eer {e:.4f} {'' if same else 'differs from results.json'}")
print("matches results.json:", ok)

NAMES = {"full": "Full", "voiced": "Voiced", "unvoiced": "Unvoiced", "average": "Average"}
STY = {"full": "-", "voiced": "--", "unvoiced": "-.", "average": ":"}
TITLE = {"for": "FoR", "tts": "Newer TTS set", "clone": "Clone set"}
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.75), sharey=True)
for a, k in zip(ax, ("for", "tts", "clone")):
    m = ds == k
    for name in P:
        f, t, _ = roc_curve(lab[m], P[name][m])
        a.plot(f, t, STY[name], lw=0.9, label=NAMES[name], color="tab:red" if name == "average" else "black")
    a.plot([0, 1], [0, 1], color="0.75", lw=0.5)
    a.set_title(TITLE[k], fontsize=7.5); a.set_xlim(0, 1); a.set_ylim(0, 1.01)
    a.set_xticks([0, 0.5, 1]); a.tick_params(labelsize=6.5)
ax[1].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(f"{OUT}/roc.png", dpi=300); plt.close(fig)

m = ds == "for"
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
bins = np.linspace(0, 1, 26)
for a, name in zip(ax, ("full", "unvoiced")):
    a.hist(P[name][m][lab[m] == 0], bins, color="0.6", label="Real")
    a.hist(P[name][m][lab[m] == 1], bins, histtype="step", color="black", lw=1.0, label="Fake")
    a.axvline(0.5, color="tab:red", lw=0.8, ls="--")
    a.set_title(NAMES[name] + " model"); a.set_xlabel("Score"); a.set_yscale("log")
ax[0].set_ylabel("Chunks"); ax[1].legend(frameon=False, loc="upper center")
fig.tight_layout(); fig.savefig(f"{OUT}/hist.png", dpi=300); plt.close(fig)

pf = P["full"][m][lab[m] == 1]
print("FoR fakes, full model: above 0.5", round(float((pf > 0.5).mean()), 3),
      "between 0.1 and 0.5", round(float(((pf > 0.1) & (pf <= 0.5)).mean()), 3))
