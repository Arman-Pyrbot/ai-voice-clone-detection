# Share of files classified correctly in the newer TTS test split, by source. A file counts as correct when the
# mean score of its chunks is on the right side of 0.5. Run tts_map.py first.
from common import OUT, scores
import numpy as np

d = np.load("data/features.npz"); M = np.load(f"{OUT}/tts_map.npz")
test = d["split"][M["idx"]] == "test"
ids = M["idx"][test]; fid = M["fid"][test]; name = M["name"][test]
P = scores(ids)
SRC = {"yt": "Real (YouTube)", "el": "ElevenLabs", "po": "Amazon Polly", "hg": "Kokoro", "hu": "Hume AI"}
print(f"{'source':15s} files " + " ".join(f"{k:>8s}" for k in P))
for p, label in SRC.items():
    files = sorted(set(f for f, n in zip(fid, name) if n.startswith(p + "_")))
    row = []
    for k in P:
        s = np.array([P[k][fid == f].mean() for f in files])
        right = (s <= 0.5) if p == "yt" else (s > 0.5)
        row.append(f"{100 * right.mean():8.1f}")
    print(f"{label:15s} {len(files):5d} " + " ".join(row))
