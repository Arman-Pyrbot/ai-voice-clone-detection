import io
import os
import tarfile
import urllib.request
from multiprocessing import Pool
import numpy as np
import librosa
import pyarrow.parquet as pq
import soundfile as sf
from audio import SR, get_chunks, get_features

RAW = "data/raw"
FOR_URL = "https://bil.eecs.yorku.ca/share/for-2sec.tar.gz"
TTS_URL = "https://huggingface.co/datasets/garystafford/deepfake-audio-detection/resolve/main/data/"


def download():
    os.makedirs(RAW, exist_ok=True)
    files = {
        "for-2sec.tar.gz": FOR_URL,
        "tts-0.parquet": TTS_URL + "train-00000-of-00002.parquet",
        "tts-1.parquet": TTS_URL + "train-00001-of-00002.parquet",
    }
    for name, url in files.items():
        if not os.path.exists(f"{RAW}/{name}"):
            print("downloading", url)
            urllib.request.urlretrieve(url, f"{RAW}/{name}")

    if not os.path.exists(f"{RAW}/for-2seconds"):
        tarfile.open(f"{RAW}/for-2sec.tar.gz").extractall(RAW, filter="data")


def process(src):
    # src is a file path, or raw audio bytes for the TTS dataset
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    y, sr = sf.read(src, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)

    feats = []
    for chunk in get_chunks(y):
        feats.append(get_features(chunk))
    return feats


def split_groups(groups, rng):
    # 70% train, 15% val, 15% test. A whole group (video or reader) goes into one split.
    groups = sorted(groups)
    rng.shuffle(groups)
    split_of = {}
    for i, g in enumerate(groups):
        if i < 0.7 * len(groups):
            split_of[g] = "train"
        elif i < 0.85 * len(groups):
            split_of[g] = "val"
        else:
            split_of[g] = "test"
    return split_of


def list_items():
    items = []  # (audio, label, split, dataset), label 0 = real, 1 = fake
    rng = np.random.default_rng(0)

    # 1. Fake-or-Real: keep the official splits
    for split, folder in [("train", "training"), ("val", "validation"), ("test", "testing")]:
        for label, cls in [(0, "real"), (1, "fake")]:
            folder_path = f"{RAW}/for-2seconds/{folder}/{cls}"
            for f in sorted(os.listdir(folder_path)):
                items.append((f"{folder_path}/{f}", label, split, "for"))

    # 2. Modern TTS set: split by source video / file, e.g. "yt_0001" or "el_0013"
    rows = pq.read_table(f"{RAW}/tts-0.parquet").to_pylist() + pq.read_table(f"{RAW}/tts-1.parquet").to_pylist()
    for label in [0, 1]:
        groups = set()
        for row in rows:
            if row["label"] == label:
                parts = os.path.basename(row["audio"]["path"]).split("_")
                groups.add(parts[0] + "_" + parts[1])
        split_of = split_groups(groups, rng)

        for row in rows:
            if row["label"] == label:
                parts = os.path.basename(row["audio"]["path"]).split("_")
                group = parts[0] + "_" + parts[1]
                items.append((row["audio"]["bytes"], label, split_of[group], "tts"))

    # 3. LibriVox readers and their Chatterbox clones (make_clone_data.py): split by reader
    real_files = sorted(os.listdir(f"{RAW}/librivox/real"))
    readers = set()
    for f in real_files:
        readers.add(f.replace(".wav", ""))
    split_of = split_groups(readers, rng)

    for f in real_files:
        reader = f.replace(".wav", "")
        items.append((f"{RAW}/librivox/real/{f}", 0, split_of[reader], "clone"))
    for f in sorted(os.listdir(f"{RAW}/librivox/fake")):
        reader = f.rsplit("_", 1)[0]  # "abc_2.mp3" -> "abc"
        items.append((f"{RAW}/librivox/fake/{f}", 1, split_of[reader], "clone"))

    return items


if __name__ == "__main__":
    download()
    items = list_items()

    # pYIN is slow, so use 6 processes
    sources = [item[0] for item in items]
    with Pool(6) as pool:
        results = pool.map(process, sources)

    X, V, U, Y, S, D = [], [], [], [], [], []
    for (src, label, split, dataset), feats in zip(items, results):
        for mel, voiced, unvoiced in feats:
            X.append(mel)
            V.append(voiced)
            U.append(unvoiced)
            Y.append(label)
            S.append(split)
            D.append(dataset)

    X, V, U, Y, S, D = np.array(X), np.array(V), np.array(U), np.array(Y), np.array(S), np.array(D)
    np.savez("data/features.npz", x=X, voiced=V, unvoiced=U, y=Y, split=S, dataset=D)

    for dataset in ["for", "tts", "clone"]:
        for split in ["train", "val", "test"]:
            m = (D == dataset) & (S == split)
            print(dataset, split, "real:", (Y[m] == 0).sum(), "fake:", (Y[m] == 1).sum())
