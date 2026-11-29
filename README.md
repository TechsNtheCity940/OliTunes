# OliTunes

Upload an isolated guitar clip, listen to the original clip, then preview and download the same plain-text tablature. The local web app accepts 16-bit PCM WAV recordings up to 60 seconds (32 MiB per request), in mono or stereo at 8–96 kHz. Choose standard or Drop D tuning, capo fret and tempo. The text layout uses a 4/4 grid.

## Try the upload workflow

Click **Load example riff**, then **Generate tab** and **Download .txt**. The example uses the same upload endpoint as a file selected from your computer. At 120 BPM in standard tuning it plays low E on beat one, G on beat two, rests on beat three, and plays an A minor triad on beat four. The [original synthesized WAV](examples/practice-riff.wav) and [expected tab](examples/practice-riff.txt) form a regression fixture.

## Run locally

From the repository root, with Python 3.11+ and Node.js 22:

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in PowerShell. Install and build once:

```sh
python -m pip install -r backend/requirements-web.txt
npm --prefix web ci
npm --prefix web run build
```

Start both the web interface and the transcription API with one command:

```sh
python backend/web_app.py
```

Open <http://127.0.0.1:5000>. During frontend development you can also run `npm --prefix web run dev` for hot reload. Its Vite proxy forwards API calls to the Python process.

## Project layout

- `web/` contains the Vite/React client adapted from [oli-phonic-tabs at b90c55c](https://github.com/TechsNtheCity940/oli-phonic-tabs/tree/b90c55cf4155afaa9bb32b64d1bd008d55e5f32c). A normal clone includes the client. To browse the original Git history locally, run `git submodule update --init upstream/oli-phonic-tabs` with access to the source repository.
- `backend/web_app.py` serves the built web interface and accepts multipart uploads at `POST /api/transcribe` (fields `audio`, `tuning`, `capo`, `bpm`). Each request processes its audio in memory. The response is plain text. The browser uses that same text for the preview and download.
- `backend/phrase_fingering.py` maps detected pitches onto strings and frets. `backend/tab_text_generator.py` formats the result. The detector tracks simultaneous spectral peaks and suppresses overtones. It can miss octave doublings and quiet notes. Accuracy on recorded guitar, distortion and full mixes still needs benchmarking.
- `frontend/` and `backend/app.py` contain the earlier interface and experimental analysis routes. The model research notes are in [docs/Transcription_Enhancement_Strategies.md](docs/Transcription_Enhancement_Strategies.md).

Run the focused backend tests from the repository root with `python -m unittest discover -s backend -p test_web_app.py`.
