# Maps each chunk of the newer TTS set back to its source file, using the same order and chunking as prepare_data.py.
# Writes analysis/out/tts_map.npz, which per_source.py needs.
import io, collections
from common import OUT
import numpy as np, librosa, soundfile as sf
import pyarrow.parquet as pq
import prepare_data as prep
from audio import SR, get_chunks

items = prep.list_items()
rows = pq.read_table(f"{prep.RAW}/tts-0.parquet").to_pylist() + pq.read_table(f"{prep.RAW}/tts-1.parquet").to_pylist()
names = [r["audio"]["path"].split("/")[-1] for lab in (0, 1) for r in rows if r["label"] == lab]
tts = [it for it in items if it[3] == "tts"]
assert len(tts) == len(names)

F, G, Y, S = [], [], [], []
for k, ((src, lab, split, _), name) in enumerate(zip(tts, names)):
    y, sr = sf.read(io.BytesIO(src), dtype="float32")
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    n = len(get_chunks(y))
    F += [k] * n; G += [name] * n; Y += [lab] * n; S += [split] * n

d = np.load("data/features.npz")
m = d["dataset"] == "tts"
same = len(F) == m.sum() and (np.array(Y) == d["y"][m]).all() and (np.array(S) == d["split"][m]).all()
print("chunks", len(F), "in features.npz", int(m.sum()), "labels and splits line up:", bool(same))
np.savez(f"{OUT}/tts_map.npz", fid=np.array(F), name=np.array(G), idx=np.where(m)[0])
test = np.array(S) == "test"
print("test chunks by prefix:", collections.Counter((n.split("_")[0], y) for n, y, t in zip(G, Y, test) if t))
