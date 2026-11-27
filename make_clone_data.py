# Real LibriVox readers + Chatterbox clones of the same readers.
# Needs the separate TTS environment: .venv-tts\Scripts\python make_clone_data.py
import json
import os
import time
import urllib.request
import soundfile as sf
import librosa
from chatterbox.tts import ChatterboxTTS

RAW = "data/raw/librivox"
os.makedirs(f"{RAW}/real", exist_ok=True)
os.makedirs(f"{RAW}/fake", exist_ok=True)

readers = json.load(open("clone_data/readers.json"))
sentences = open("clone_data/harvard.txt", encoding="utf-8").read().splitlines()
model = ChatterboxTTS.from_pretrained(device="cuda")

n = 0
for reader, (item, name, length) in readers.items():
    n += 1
    if os.path.exists(f"{RAW}/fake/{reader}_2.mp3"):
        continue  # already done in an earlier run

    mp3 = f"{RAW}/{name}"
    if not os.path.exists(mp3):
        url = f"https://archive.org/download/{item}/{name}"
        req = urllib.request.Request(url, headers={"User-Agent": "student-project"})
        try:
            data = urllib.request.urlopen(req).read()
        except Exception as e:
            print("download failed:", name, e)
            continue
        with open(mp3, "wb") as f:
            f.write(data)
        time.sleep(1)

    y, sr = sf.read(mp3, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    sf.write(f"{RAW}/real/{reader}.wav", y[25 * sr:65 * sr], sr)  # 40 s of real speech
    sf.write(f"{RAW}/ref.wav", y[15 * sr:25 * sr], sr)  # 10 s voice sample to clone from

    # 3 clones per reader, each reading 4 Harvard sentences
    for i in range(3):
        start = (12 * (n - 1) + 4 * i) % len(sentences)
        text = " ".join(sentences[start:start + 4])
        wav = model.generate(text, audio_prompt_path=f"{RAW}/ref.wav")[0].numpy()
        wav = librosa.resample(wav, orig_sr=model.sr, target_sr=22050)
        # saved as MP3 like the real LibriVox files, so MP3 compression can't be a clue
        sf.write(f"{RAW}/fake/{reader}_{i}.mp3", wav, 22050)
    print(reader)
