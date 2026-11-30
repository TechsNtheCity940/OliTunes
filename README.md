# OliTunes learning release 0.1

Upload a WAV, MP3 or FLAC, practice a measure against the recording, correct a string or fret, and download an aligned plain-text guitar tab. The local app accepts recordings up to 20 minutes and 256 MiB per request. Adjustable tempo and meter assume a steady beat beginning at time zero.

## Run the packaged version

Extract the learning ZIP into a folder. In that folder, with Python 3.11 or 3.12:

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```sh
python -m pip install -r backend/requirements-web.txt
python backend/web_app.py
```

Open <http://127.0.0.1:5000>. The ZIP includes the built interface. For a source checkout, build it once with Node 22 using `npm --prefix web ci` and `npm --prefix web run build`.

## Learn a song

1. Choose a recording or **Load example riff**. Select **Isolated guitar** for a guitar-only recording. **Full mix · combined arrangement** transcribes the audible mixture and may include bass, vocals or drums.
2. Set tuning, capo, BPM and beats per bar, then **Generate tab**. One local worker processes queued recordings. The example plays low E, G, one beat of rest and an A minor triad at 120 BPM.
3. Choose a measure, set playback speed, enable **Loop measure**, and click **Play measure**. This plays the original upload. String 1 is the highest string. Numbered beat columns, vertical bar lines, sixteenth-note spacing and sustain marks show where notes land. Two-digit frets have dedicated space.
4. Pick an event in that measure. Correct its fret or select a different string and the corresponding fret. **Save correction** updates the structured notes and text together. **Download .txt** saves that revision. Download before closing the page. The local service keeps finished jobs in memory for the current process and reclaims inactive results when later uploads arrive.

## Basic Pitch preview

Install the optional ONNX engine in the same virtual environment, then restart the app.

```sh
python -m pip install -r backend/requirements-basic-pitch.txt
python -m pip install --no-deps basic-pitch==0.4.0
```

The wheel includes the ONNX model. Installing it separately lets the preview use ONNX directly. Select **Basic Pitch (preview)** under **Transcription engine**, then generate, practice and download the tab through the usual controls. The default engine is **OliTunes**. To compare results, use the same upload and settings and change the engine. **Isolated guitar** provides the clearest input. For a song with multiple instruments, **Full mix · isolate guitar (Demucs)** runs guitar separation before the selected engine.

## Optional guitar separation

Install Demucs into the same virtual environment (`python -m pip install demucs`). A working combination in the test environment used CPU PyTorch and torchaudio 2.5.1. Select **Full mix · isolate guitar (Demucs)**. The first run fetches model weights for `htdemucs_6s`. The worker analyzes its guitar stem and reports separation failures. Accuracy depends on the mix and can be worse than the combined arrangement. Multiple guitarists may share one output. The example and ordinary uploads run without Demucs.

## Source and tests

The imported Vite client lives in `web/`. Its [original history](https://github.com/TechsNtheCity940/oli-phonic-tabs/tree/b90c55cf4155afaa9bb32b64d1bd008d55e5f32c) is pinned in the repository. The original frontend and experimental model routes are retained separately. `backend/web_app.py` serves the client. The background song API uses `POST /api/songs` and `GET/PATCH /api/songs/<id>`. The older synchronous WAV endpoint is available for existing callers.

Run `python -m unittest discover -s backend -p test_song_learning.py` and `python -m unittest discover -s backend -p test_web_app.py`. The accompanying [O.L.I.Phonic model review](docs/OLIPhonic-model-review.md) describes the separate experimental model.
