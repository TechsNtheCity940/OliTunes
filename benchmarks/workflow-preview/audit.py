"""Audit raw Basic Pitch detections, mapped tab notes, and optional Demucs separation."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "benchmarks/guitarset")]
from basic_pitch_detector import load_model, predict_notes
from evaluate import metrics
from phrase_fingering import assign_phrase
from song_jobs import RATE, decode


def annotations(path):
    layers = json.loads(path.read_text())["annotations"]
    notes = [
        dict(time=note["time"], duration=note["duration"], midi=int(note["value"]))
        for layer in layers if layer["namespace"] == "note_midi"
        for note in layer["data"]
    ]
    tempo = next(layer["data"][0] for layer in layers if layer["namespace"] == "tempo")
    return notes, tempo["value"], tempo["duration"]


def audit(path, reference, bpm, length, model, working):
    audio, _ = decode(path)
    input_path = working / "detector-input.wav"
    sf.write(input_path, audio, RATE, subtype="FLOAT")
    events = predict_notes(input_path, model, filter_octaves=False)
    mapped, warnings = assign_phrase(events)
    return dict(
        raw=metrics(reference, events, bpm, length),
        tab=metrics(reference, mapped, bpm, length),
        mapping_warnings=len(warnings),
    )


def backing_test(data, working, guitar, reference, bpm, length, model):
    # The comparison holds the annotated guitar take fixed. Backing is from a separate session.
    samples, rate = sf.read(guitar, dtype="float32", always_2d=True)
    if rate != 48000:
        raise ValueError("Expected EGSet12 v1 at 48 kHz")
    samples = resample_poly(samples[:, 0], 147, 160)
    with np.load(data / "grunge.npz", allow_pickle=False) as tracks:
        backing = tracks["bass/S02"][:, :len(samples)] + tracks["drums/S01"][:, :len(samples)]
    backing *= np.linalg.norm(np.stack([samples, samples])) / np.linalg.norm(backing)
    mix = backing + samples
    mix *= .95 / max(.95, np.max(np.abs(mix)))
    path = working / "backed.wav"
    sf.write(path, mix.T, 44100, subtype="FLOAT")
    raw = audit(path, reference, bpm, length, model, working)
    subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs_6s", "--two-stems",
                    "guitar", "-d", "cpu", "-o", str(working), str(path)], check=True, timeout=1800)
    stem = working / "htdemucs_6s/backed/guitar.wav"
    separated = audit(stem, reference, bpm, length, model, working)
    return {"recorded backing": raw, "Demucs guitar stem": separated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--separation", action="store_true")
    args = parser.parse_args()
    model = load_model()
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        working = Path(folder)
        for take in ("06", "01"):
            guitar = args.data / f"{take}.wav"
            reference, bpm, length = annotations(args.data / f"{take}.jams")
            results[take] = {"isolated guitar": audit(guitar, reference, bpm, length, model, working)}
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            if take == "01" and args.separation:
                results[take].update(backing_test(args.data, working, guitar, reference, bpm, length, model))
                args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
