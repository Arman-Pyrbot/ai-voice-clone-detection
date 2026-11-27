# Mean mel-band level per class and dataset, and log-mel spectrograms of a real demo clip and its clone.
from common import OUT
import numpy as np, librosa
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audio import SR, get_chunks

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6})
d = np.load("data/features.npz")
x = d["x"]
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.7), sharey=True)
for a, k, t in zip(ax, ("for", "tts", "clone"), ("FoR", "Newer TTS set", "Clone set")):
    for y, sty, name in ((0, "-", "Real"), (1, "--", "Fake")):
        m = (d["dataset"] == k) & (d["y"] == y)
        prof = np.concatenate([x[i:i + 2000][m[i:i + 2000]].mean(axis=2) for i in range(0, len(x), 2000)]).mean(0)
        a.plot(np.arange(64), prof, sty, color="black", lw=0.9, label=name)
    a.set_title(t, fontsize=7.5); a.set_xlabel("Mel band"); a.tick_params(labelsize=6.5)
ax[0].set_ylabel("Mean level (scaled)"); ax[2].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{OUT}/meanspec.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.55), sharey=True)
for a, f, t in zip(ax, ("demo/real/real_librivox_ac.wav", "demo/fake/clone_chatterbox_ac.wav"),
                   ("Real (LibriVox)", "Chatterbox clone")):
    y, _ = librosa.load(f, sr=SR, mono=True)
    c = get_chunks(y)[0]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=c, sr=SR, n_fft=1024, hop_length=256, n_mels=64), ref=np.max)
    a.imshow(np.maximum(mel, -80), origin="lower", aspect="auto", cmap="magma", extent=(0, 2, 0, 64))
    a.set_title(t, fontsize=7.5); a.set_xlabel("Time (s)"); a.tick_params(labelsize=6.5)
ax[0].set_ylabel("Mel band")
fig.tight_layout(); fig.savefig(f"{OUT}/pair.png", dpi=300); plt.close(fig)
print("saved meanspec.png and pair.png")
