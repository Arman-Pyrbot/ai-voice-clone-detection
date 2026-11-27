import numpy as np
import librosa
import torch
import torch.nn as nn
from audio import SR, get_chunks, get_features

REGIONS = ["full", "voiced", "unvoiced"]


def apply_region(x, voiced, unvoiced, region):
    # x is (batch, 1, 64, 126). Frames that are not in the region are set to -1 (silence).
    if region == "full":
        return x
    if region == "voiced":
        mask = voiced
    else:
        mask = unvoiced
    mask = mask[:, None, None, :]
    return torch.where(mask, x, -1.0)


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def make_model():
    return nn.Sequential(
        conv_block(1, 16),
        conv_block(16, 32),
        conv_block(32, 64),
        conv_block(64, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(128, 1),
        nn.Flatten(0),  # (batch, 1) -> (batch)
    )


def load_models():
    models = {}
    for region in REGIONS:
        model = make_model()
        model.load_state_dict(torch.load(f"models/{region}.pt", map_location="cpu"))
        model.eval()
        models[region] = model
    return models


def predict(path, models):
    y, _ = librosa.load(path, sr=SR, mono=True)

    mels, voiced, unvoiced = [], [], []
    for chunk in get_chunks(y):
        m, v, u = get_features(chunk)
        mels.append(m)
        voiced.append(v)
        unvoiced.append(u)

    x = torch.tensor(np.array(mels), dtype=torch.float32).unsqueeze(1)
    v = torch.tensor(np.array(voiced))
    u = torch.tensor(np.array(unvoiced))

    # fake probability from each model, averaged over all chunks
    scores = {}
    with torch.no_grad():
        for region in REGIONS:
            out = models[region](apply_region(x, v, u, region))
            scores[region] = torch.sigmoid(out).mean().item()

    scores["fused"] = (scores["full"] + scores["voiced"] + scores["unvoiced"]) / 3
    return scores
