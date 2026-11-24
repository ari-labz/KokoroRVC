# KokoroRVC

> **Built on [hexgrad/kokoro](https://github.com/hexgrad/kokoro) and [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).** Both are vendored here as git subtrees (`kokoro/` and `rvc/`). All credit for them belongs to their original authors, and their own READMEs and licences are kept in those folders.

# KokoroRVC voice module for ARI

This is a **voice module** for [ARI](https://github.com/ari-labz/A.R.I). A voice module is a small, self-contained HTTP server that ARI starts, talks to over the shared voice module contract (`/info`, `/health`, `/synthesise`, plus the training endpoints), and stops when ARI exits. ARI has no engine-specific code, so any engine that speaks the contract can be dropped in.

KokoroRVC is ARI's **fast, lightweight** voice. It combines two models:

1. **Kokoro** turns text into speech. It is an 82M-parameter TTS model, small enough to speak quickly and stay light on memory.
2. **RVC** (Retrieval-based Voice Conversion) then converts that speech into the voice you trained, so the result sounds like your voice rather than Kokoro's.

It's built for speed and to use as little RAM as possible, so ARI can reply quickly while the language models keep most of the machine.

### How it works

```
text ──► Kokoro (af_heart, 24 kHz) ──► resample to 16 kHz ──► RVC (HuBERT features + RMVPE pitch) ──► 24 kHz WAV
```

- **Pitch matching.** RVC keeps the pitch it's given, so a high voice would come out at Kokoro's lower pitch. Training records the voice's median pitch (`target_f0` in `voice_settings.json`), and `serve.py` shifts Kokoro by the right number of semitones automatically. A `pitch` set in `voice_settings.json` or sent with the request overrides it.
- **No voice yet?** A voice folder without a `model.pth` speaks plain Kokoro, so the module runs (and can train) before its first voice exists.
- **Output** is resampled to 24 kHz, the rate everything that plays ARI's voice expects.

Sliders exposed to ARI: **Speed**, **Pitch** (semitones), **Voice likeness** (RVC `index_rate`) and **Consonant protection** (RVC `protect`).

### Training

`/train` runs `train.py`, which drives RVC's own steps from a folder of clips:

1. Slice and resample to 40 kHz (only the audio files are handed over, so transcripts in the folder don't break it)
2. Extract pitch with RMVPE
3. Extract speech features with HuBERT
4. Train from RVC's pretrained v2 40k base
5. Build the retrieval index and copy the result into the voice folder as `model.pth`

Progress is reported the same way StyleTTS2 does (`Epoch [n/total]` and `LOSS_JSON` lines), so ARI's Voice Synthesis tab works unchanged. Pause stops on the epoch after a checkpoint is saved, so nothing is lost and resume continues from it. Every save is also exported as `<voice>_epoch<N>.pth`, so you can listen to and load any checkpoint, not just the latest.

### Files

- `serve.py` — the voice module server (synthesis, model loading, training endpoints)
- `train.py` — trains an RVC voice from a folder of clips
- `setup.py` — `python setup.py install` builds the module's venv, installs Kokoro and RVC's dependencies, and downloads RVC's pretrained assets (HuBERT, RMVPE, v2 40k base). Safe to re-run; it skips what's already done.

### Changes to the upstream code

- `rvc/infer/vc/pipeline.py` — the retrieval search can run in NumPy against a plain feature matrix (`model_features.npy`) instead of a faiss index, because faiss segfaults inside this process on macOS. Training saves that matrix alongside the voice.

Everything else in `kokoro/` and `rvc/` is unchanged; the ARI integration lives in `serve.py`, `train.py` and `setup.py`.
