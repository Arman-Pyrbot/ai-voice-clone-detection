# Shared helpers for the analysis scripts. Run them from the repo root, e.g. python analysis/eval_plots.py
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)


def scores(idx):
    """Scores of the three saved models, and their average, for the chunks at idx in features.npz."""
    import numpy as np, torch
    from model import REGIONS, make_model, apply_region
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load("data/features.npz")
    P = {}
    for r in REGIONS:
        m = make_model().to(dev); m.load_state_dict(torch.load(f"models/{r}.pt", map_location=dev)); m.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                j = idx[i:i + 512]
                x = torch.tensor(d["x"][j]).unsqueeze(1).float().to(dev)
                v = torch.tensor(d["voiced"][j]).to(dev); u = torch.tensor(d["unvoiced"][j]).to(dev)
                out.append(torch.sigmoid(m(apply_region(x, v, u, r))).cpu())
        P[r] = torch.cat(out).numpy()
    P["average"] = (P["full"] + P["voiced"] + P["unvoiced"]) / 3
    return P
