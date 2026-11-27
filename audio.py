import numpy as np
import librosa

SR = 16000          # sample rate
CLIP_LEN = 2 * SR   # 2-second chunks
HOP = 256


def get_chunks(y):
    # remove silence at the start/end and normalise the volume
    y, _ = librosa.effects.trim(y, top_db=40)
    y = y / (np.abs(y).max() + 1e-9)

    if len(y) < CLIP_LEN:
        y = np.pad(y, (0, CLIP_LEN - len(y)))

    chunks = []
    for start in range(0, len(y) - CLIP_LEN + 1, CLIP_LEN):
        chunks.append(y[start:start + CLIP_LEN])
    return chunks


def get_features(y):
    # log-mel spectrogram: 64 mel bands x 126 frames, scaled to about -1..1
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=64)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel + 40) / 40

    # pYIN says for every frame whether there is a pitch (voiced) or not
    f0, voiced, voiced_prob = librosa.pyin(y, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=HOP)

    # unvoiced = no pitch, but loud enough to not be silence
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    loudness = librosa.amplitude_to_db(rms, ref=np.max)
    unvoiced = (loudness > -40) & (voiced == False)

    return mel.astype(np.float16), voiced, unvoiced
