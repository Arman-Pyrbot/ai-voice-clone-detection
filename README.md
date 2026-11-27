# AI Voice Clone Detection

Upload a voice recording and the app tells you whether it sounds real or AI-generated.

Team: Arman Pyrbot (S24CSEU0681), Anupam Udeniya (S24CSEU0641), Tanmay Jain (S24CSEU0580)

Guide: Prof. Kimmi Gupta, School of Computer Science Engineering and Technology, Bennett University

The report, paper and slides are in `docs/`.

## How it works

The audio is cut into 2-second chunks and turned into spectrograms. Three small CNNs look at each chunk: one sees the whole chunk, one only the voiced frames (vowels) and one only the unvoiced frames (sounds like s, f, sh). Their scores are averaged. The voiced/unvoiced idea comes from Sivaraman, Tak and Khoury (ICASSP 2025).

## Files

| File | What it does |
|---|---|
| `audio.py` | Chunks, spectrograms, voiced/unvoiced frames |
| `model.py` | The CNN and prediction |
| `prepare_data.py` | Downloads the datasets and builds the features |
| `make_clone_data.py` | Makes our LibriVox voice-clone training data |
| `train.py` | Trains and tests the three CNNs |
| `test_demo.py` | Runs the model on the demo set |
| `app.py` | The web page |
| `models/` | Trained weights and test results |
| `clone_data/` | Reader list and sentences used for the clones |
| `demo/` | 20 demo clips that were not used in training (see `demo/SOURCES.md`) |
| `analysis/` | Scripts for the extra figures and tables in the paper |
| `docs/` | Report, paper, slides and architecture diagram |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Then open http://127.0.0.1:7860 and upload a recording, or click one of the demo clips.

To run the model on the whole demo set:

```bash
python test_demo.py
```

## Retraining

Making the voice clones needs Chatterbox, which runs in a separate Python 3.12 environment:

```bash
py -3.12 -m venv .venv-tts
.venv-tts\Scripts\pip install chatterbox-tts edge-tts "setuptools<81"
.venv-tts\Scripts\pip install --force-reinstall --no-deps torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

Then:

```bash
.venv-tts\Scripts\python make_clone_data.py
python prepare_data.py
python train.py
```

Making the clones takes the longest (under an hour on a laptop GPU).

## Analysis

These need `data/` from `prepare_data.py` and write to `analysis/out/`:

```bash
python analysis/eval_plots.py   # ROC curves and score histograms, checks against models/results.json
python analysis/tts_map.py      # links TTS chunks to their source files
python analysis/per_source.py   # results per TTS service (run tts_map.py first)
python analysis/plots.py        # mean mel spectrum per class, real vs clone spectrograms
```

## Data

- Fake-or-Real, 2-second version (Reimao and Tzerpos, 2019): https://bil.eecs.yorku.ca/datasets/
- garystafford/deepfake-audio-detection (CC BY 4.0): https://huggingface.co/datasets/garystafford/deepfake-audio-detection
- Our own set: real speech from LibriVox readers (public domain) and Chatterbox clones of the same readers

## Results

On the test sets (full numbers in `models/results.json`):

| Model | Fake-or-Real acc. | TTS set acc. | Clone set acc. |
|---|---|---|---|
| Whole clip | 76.7% | 90.4% | 94.5% |
| Voiced only | 91.9% | 84.1% | 79.4% |
| Unvoiced only | 96.0% | 88.1% | 81.7% |
| Average of 3 | 93.8% | 90.2% | 93.5% |

On the demo set it gets 15 of 20 right. It still misses some clones, and ElevenLabs voices are the hardest to catch (60% of ElevenLabs test files caught, against 91 to 100% for Amazon Polly, Kokoro and Hume AI). Our first version, trained without our clone set, missed every demo clone. The report explains why.
