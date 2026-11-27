import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from model import REGIONS, make_model, apply_region

torch.manual_seed(0)
np.random.seed(0)
device = "cuda"

data = np.load("data/features.npz")
x = torch.tensor(data["x"]).unsqueeze(1).to(device)
v = torch.tensor(data["voiced"]).to(device)
u = torch.tensor(data["unvoiced"]).to(device)
y = torch.tensor(data["y"], dtype=torch.float32).to(device)
labels = data["y"]
split = data["split"]
dataset = data["dataset"]

train_ids = np.where(split == "train")[0]
val_ids = np.where(split == "val")[0]
test_ids = np.where(split == "test")[0]


def get_probs(model, region, ids):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(ids), 512):
            b = ids[i:i + 512]
            out = model(apply_region(x[b].float(), v[b], u[b], region))
            probs.append(torch.sigmoid(out).cpu())
    return torch.cat(probs).numpy()


def equal_error_rate(lab, score):
    # threshold where false positive rate = false negative rate
    fpr, tpr, _ = roc_curve(lab, score)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2


test_probs = {}
for region in REGIONS:
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_acc = 0

    for epoch in range(15):
        model.train()
        order = np.random.permutation(train_ids)
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            out = model(apply_region(x[b].float(), v[b], u[b], region))
            loss = F.binary_cross_entropy_with_logits(out, y[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_pred = get_probs(model, region, val_ids) > 0.5
        acc = (val_pred == labels[val_ids]).mean()
        print(f"{region:8s} epoch {epoch + 1:2d}  loss {loss.item():.3f}  val acc {acc:.4f}")

        # keep the epoch with the best validation accuracy
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), f"models/{region}.pt")

    model.load_state_dict(torch.load(f"models/{region}.pt"))
    test_probs[region] = get_probs(model, region, test_ids)

test_probs["fused"] = (test_probs["full"] + test_probs["voiced"] + test_probs["unvoiced"]) / 3

results = {}
print("\nmodel      dataset  accuracy  EER")
for name in ["full", "voiced", "unvoiced", "fused"]:
    results[name] = {}
    for ds in ["for", "tts", "clone"]:
        m = dataset[test_ids] == ds
        p = test_probs[name][m]
        lab = labels[test_ids][m]
        acc = ((p > 0.5) == lab).mean()
        eer = equal_error_rate(lab, p)
        results[name][ds] = {"accuracy": float(acc), "eer": float(eer)}
        print(f"{name:10s} {ds:7s} {acc:8.2%} {eer:6.2%}")

with open("models/results.json", "w") as f:
    json.dump(results, f, indent=2)
