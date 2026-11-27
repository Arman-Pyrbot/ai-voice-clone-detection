# Demo set

None of these voices or recordings are used for training. The 8 LibriVox readers here are excluded from `make_clone_data.py`.

## Real (8 clips, 20 s each)

Cut from 20 s to 40 s of LibriVox recordings (public domain, archive.org). Reader initials are in the file names.

| File | Recording |
|---|---|
| real_librivox_td.wav | Short Poetry Collection 281 (2026), "Bei Hennef" |
| real_librivox_lcw.wav | Short Poetry Collection 281 (2026), "Blessed Thoughts" |
| real_librivox_bk.wav | Short Poetry Collection 281 (2026), "Dana" |
| real_librivox_fm.wav | Short Poetry Collection 281 (2026), "Oh Captain My Captain" |
| real_librivox_ehb.wav | Short Poetry Collection 281 (2026), "November" |
| real_librivox_py.wav | Short Poetry Collection 001 (2006), "Abou Ben Adhem" |
| real_librivox_ce.wav | Short Poetry Collection 001 (2006), "Dover Beach" |
| real_librivox_ac.wav | Short Poetry Collection 001 (2006), "The Road Not Taken" |

Links: https://archive.org/details/spc281_2611_librivox and https://archive.org/details/short_poetry_001_librivox

## Fake (12 clips)

Made by `make_fakes.py`.

- `clone_chatterbox_*.wav`: voice clones of the 8 readers above, made with Chatterbox (Resemble AI, open source, run locally on the GPU). Each clone uses a separate 12-second sample of the reader (`ref/`, 45 s to 57 s of the same recording) and reads a different, everyday text.
- `tts_edge_*.mp3`: 4 stock Microsoft neural voices (two Indian English, one British, one American) made with edge-tts.
