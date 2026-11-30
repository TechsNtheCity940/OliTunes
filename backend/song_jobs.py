"""Bounded local background jobs. Uploads live only for the processing attempt."""
import math
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
import soundfile as sf
from flask import Blueprint, jsonify, request
from scipy.signal import resample_poly
from werkzeug.utils import secure_filename

from phrase_fingering import TUNINGS, assign_phrase
from song_score import edit_note, render
from pitch_tracking import melody_notes
from basic_pitch_detector import load_model, predict_notes

jobs_api = Blueprint("songs", __name__)
pool = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs = {}
RATE = 12000
MAX_SECONDS = 20 * 60
ENGINES = {"released", "basic-pitch"}


@lru_cache(maxsize=1)
def basic_pitch_model():
    try:
        return load_model()
    except ImportError as exc:
        raise ValueError(
            "Basic Pitch preview requires the optional Basic Pitch dependencies. "
            "See the README for installation."
        ) from exc


def detect_notes(audio, folder, engine, duration):
    if engine == "released":
        return melody_notes(audio, RATE)
    path = Path(folder) / "basic-pitch-input.wav"
    sf.write(path, audio, RATE, subtype="FLOAT")
    notes = predict_notes(path, basic_pitch_model(), filter_octaves=False)
    # The model pads inference windows. Keep the score within the recording.
    return [
        dict(note, duration=min(note["duration"], duration - note["time"]))
        for note in notes if 0 <= note["time"] < duration and note["duration"] > 0
    ]


def decode(path):
    with sf.SoundFile(path) as src:
        if src.format not in {"WAV", "WAVEX", "FLAC", "MP3"}:
            raise ValueError("Use WAV, MP3 or FLAC.")
        if not 8000 <= src.samplerate <= 192000 or not 1 <= src.channels <= 8:
            raise ValueError("Unsupported channel count or sample rate.")
        duration = len(src) / src.samplerate
        if not 0 < duration <= MAX_SECONDS:
            raise ValueError("Choose a recording up to 20 minutes long.")
        divisor = math.gcd(RATE, src.samplerate)
        blocks = []
        while True:
            chunk = src.read(src.samplerate * 10, dtype="float32", always_2d=True)
            if not len(chunk):
                break
            blocks.append(resample_poly(chunk.mean(axis=1), RATE // divisor, src.samplerate // divisor))
        return np.concatenate(blocks), duration


def process(job_id, folder, path, setup):
    try:
        with lock:
            jobs[job_id]["status"] = "decoding"
        audio, duration = decode(path)
        part = "Isolated guitar"
        if setup["mode"] == "mix":
            part = "Full mix: combined arrangement; other instruments can appear."
        if setup["mode"] == "separate":
            with lock:
                jobs[job_id]["status"] = "separating guitar"
            part = "Estimated guitar stem (combined guitars)"
            # Decode to a known WAV before Demucs so every accepted format follows the same path.
            with sf.SoundFile(path) as src, sf.SoundFile(Path(folder)/"source.wav", "w",
                    samplerate=src.samplerate, channels=src.channels) as dest:
                for block in src.blocks(blocksize=65536, dtype="float32"):
                    dest.write(block)
            result = subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs_6s",
                "--two-stems", "guitar", "-o", folder, str(Path(folder)/"source.wav")],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
            if result.returncode:
                raise ValueError("Guitar separation failed. Check the optional Demucs installation and model weights.")
            audio, _ = decode(Path(folder)/"htdemucs_6s/source/guitar.wav")
        with lock:
            jobs[job_id]["status"] = "transcribing"
        notes = detect_notes(audio, folder, setup["engine"], duration)
        positions, warnings = assign_phrase(notes, setup["tuning"], setup["capo"])
        score = dict(setup, duration=duration, notes=positions, warnings=warnings, part=part)
        outcome = dict(status="ready", score=score, text=render(score))
    except (ValueError, sf.LibsndfileError, subprocess.TimeoutExpired) as exc:
        outcome = dict(status="failed", error=str(exc))
    except Exception:
        import logging
        logging.exception("Song transcription failed")
        outcome = dict(status="failed", error="Transcription failed.")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    with lock:
        jobs[job_id] = dict(outcome, updated=time.monotonic())


@jobs_api.post("/api/songs")
def submit():
    upload = request.files.get("audio")
    try:
        bpm, capo, beats = (int(request.form.get(key, default)) for key, default in
                            (("bpm",120), ("capo",0), ("beats",4)))
        tuning = request.form.get("tuning", "standard")
        mode = request.form.get("mode", "isolated")
        engine = request.form.get("engine", "released")
        if engine not in ENGINES:
            return {"error": "Choose a supported transcription engine."}, 400
        if upload is None or tuning not in TUNINGS or mode not in {"isolated","mix","separate"} or not (
                30 <= bpm <= 300 and 0 <= capo <= 24 and beats in (2,3,4,5,7)):
            raise ValueError
    except (ValueError, TypeError):
        return {"error":"Invalid upload or song settings."}, 400
    title = Path(secure_filename(upload.filename or "Recording")).stem or "Recording"
    job_id = uuid4().hex
    with lock:
        for key in list(jobs):
            if jobs[key]["status"] in ("ready","failed") and time.monotonic()-jobs[key]["updated"] > 3600:
                del jobs[key]
        if len(jobs) >= 32 or sum(j["status"] not in ("ready","failed") for j in jobs.values()) >= 4:
            return {"error":"Local job capacity reached. Download finished work and retry later."}, 429
        jobs[job_id] = {"status":"queued"}
    folder = None
    try:
        folder = tempfile.mkdtemp(prefix="olitunes-")
        path = Path(folder)/"upload"
        upload.save(path)
        pool.submit(process, job_id, folder, path, dict(
            title=title, bpm=bpm, beats=beats, capo=capo, tuning=tuning, mode=mode, engine=engine))
    except Exception:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        with lock:
            del jobs[job_id]
        raise
    return {"id":job_id}, 202


@jobs_api.route("/api/songs/<job_id>", methods=["GET","PATCH"])
def result(job_id):
    with lock:
        job = jobs.get(job_id)
        if job is None:
            return {"error":"Job expired or unavailable."}, 404
        if request.method == "PATCH":
            if job["status"] != "ready":
                return {"error":"The tab is still processing."}, 409
            data = request.get_json()
            try:
                if not isinstance(data, dict) or any(type(data.get(k)) is not int for k in ("index","string","fret")):
                    raise ValueError("Enter integer note, string and fret values.")
                edit_note(job["score"], data["index"], data["string"], data["fret"])
            except ValueError as exc:
                return {"error":str(exc)}, 400
            job["text"] = render(job["score"])
        if job["status"] in ("ready","failed"):
            job["updated"] = time.monotonic()
        return jsonify({k:v for k,v in job.items() if k != "updated"})
