"""Local OliTunes web entry point for short, isolated melodic WAV recordings."""
import wave
from uuid import uuid4
from pathlib import Path

import numpy as np
from flask import Flask, Response, request, send_from_directory
from werkzeug.utils import secure_filename

from phrase_fingering import MAX_FRET, TUNINGS, assign_phrase
from tab_text_generator import TabTextGenerator

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024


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


def frame_pitches(frame, taper, bins, low, high):
    """Find prominent fundamentals and suppress their overtones within this frame."""
    if np.sqrt(np.mean(frame ** 2)) <= 0.007:
        return []
    spectrum = np.abs(np.fft.rfft(frame * taper, n=2 * (len(bins) - 1)))
    band = spectrum[low - 1:high + 1]
    peaks = low + np.flatnonzero((band[1:-1] > band[:-2]) & (band[1:-1] >= band[2:]))
    if not len(peaks):
        return []
    threshold = max(spectrum[peaks]) * 0.16
    fundamentals = []
    for peak in peaks[spectrum[peaks] >= threshold]:
        frequency = bins[peak]
        # A harmonic series creates several peaks for one plucked string.
        if any(abs(frequency - round(frequency / base) * base) <= max(5, frequency * 0.012)
               and round(frequency / base) >= 2 for base in fundamentals):
            continue
        fundamentals.append(frequency)
        if len(fundamentals) == 6:
            break
    return [round(69 + 12 * np.log2(f / 440)) for f in fundamentals]


def melody_notes(audio, rate):
    hop = round(rate * 0.02)
    window = 4 * hop
    padded = np.pad(audio, (window // 2, window // 2))
    taper = np.hanning(window)
    bins = np.fft.rfftfreq(4 * window, 1 / rate)
    low, high = np.searchsorted(bins, [60, 1400])
    active, notes = {}, []
    for offset in range(0, len(audio) + hop, hop):
        pitches = set()
        if offset < len(audio):
            pitches.update(frame_pitches(padded[offset:offset + window], taper, bins, low, high))
        for pitch in active.keys() - pitches:
            start = active.pop(pitch)
            end = min(offset, len(audio))
            if end - start >= 3 * hop:
                notes.append(dict(midi=pitch, time=start / rate, duration=(end - start) / rate))
        for pitch in pitches - active.keys():
            active[pitch] = offset
    return sorted(notes, key=lambda note: (note["time"], note["midi"]))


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
