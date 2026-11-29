"""Local web entry point for song jobs and the original synchronous WAV endpoint."""
import wave
from uuid import uuid4
from pathlib import Path

import numpy as np
from flask import Flask, Response, request, send_from_directory
from werkzeug.utils import secure_filename

from pitch_tracking import melody_notes
from song_jobs import jobs_api
from phrase_fingering import MAX_FRET, TUNINGS, assign_phrase
from tab_text_generator import TabTextGenerator

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
app = Flask(__name__, static_folder=None)
app.register_blueprint(jobs_api)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024


def read_wav(stream):
    with wave.open(stream, "rb") as wav:
        rate, channels = wav.getframerate(), wav.getnchannels()
        count = wav.getnframes()
        if wav.getsampwidth() != 2 or channels not in (1, 2) or not 8000 <= rate <= 96000:
            raise ValueError("Use a 16-bit PCM WAV, mono or stereo, sampled at 8–96 kHz.")
        if not 0 < count <= 60 * rate:
            raise ValueError("Choose a clip between 0 and 60 seconds long.")
        raw = wav.readframes(count)
        if len(raw) != count * channels * 2:
            raise ValueError("Incomplete WAV data.")
        audio = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
        return audio.mean(axis=1) / 32768, rate


@app.get("/")
def index():
    return send_from_directory(DIST, "index.html")


@app.get("/assets/<path:name>")
def asset(name):
    return send_from_directory(DIST / "assets", name)


@app.get("/examples/practice-riff.wav")
def practice_riff():
    return send_from_directory(DIST.parents[1] / "examples", "practice-riff.wav")


@app.post("/api/transcribe")
def transcribe():
    upload = request.files.get("audio")
    if upload is None:
        return {"error": "Select a WAV file."}, 400
    tuning = request.form.get("tuning", "standard")
    try:
        capo = int(request.form.get("capo", 0))
        bpm = int(request.form.get("bpm", 120))
        if tuning not in TUNINGS or not 0 <= capo <= MAX_FRET or not 30 <= bpm <= 300:
            raise ValueError("Check the tuning, capo and tempo.")
        audio, rate = read_wav(upload.stream)
    except (wave.Error, EOFError):
        return {"error": "Could not decode this PCM WAV file."}, 400
    except ValueError as error:
        return {"error": str(error)}, 400

    positions, warnings = assign_phrase(melody_notes(audio, rate), tuning, capo)
    title = Path(secure_filename(upload.filename or "Recording")).stem or "Recording"
    tab = TabTextGenerator().generate_text_tab(positions, dict(
        title=title, artist="Unknown", tempo=bpm, tuning=tuning, capo=capo, key="Unspecified"))
    if warnings:
        tab += "\n" + "\n".join(f"{w['time']:.2f}s: {w['reason']}" for w in warnings)
    return Response(tab, mimetype="text/plain", headers={"X-Transcription-ID": str(uuid4())})


if __name__ == "__main__":
    if not (DIST / "index.html").is_file():
        raise SystemExit("Build the web app first: npm --prefix web run build")
    app.run(host="127.0.0.1", port=5000)
