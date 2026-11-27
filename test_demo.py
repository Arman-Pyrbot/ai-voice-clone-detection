import glob
import os
from model import load_models, predict

models = load_models()

files = sorted(glob.glob("demo/real/*")) + sorted(glob.glob("demo/fake/*"))
correct = 0
for f in files:
    score = predict(f, models)["fused"]
    is_fake = "fake" in os.path.dirname(f)
    predicted_fake = score > 0.5

    if predicted_fake == is_fake:
        correct += 1
        result = "OK"
    else:
        result = "WRONG"

    label = "fake" if is_fake else "real"
    print(f"{os.path.basename(f):38s} {label}  score {score:.2f}  {result}")

print(f"\n{correct}/{len(files)} correct")
