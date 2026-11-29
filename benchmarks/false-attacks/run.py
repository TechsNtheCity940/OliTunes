"""Reproduce the frozen weak-octave candidate on EGSet12 v1."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

import soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(HERE.parent / "guitarset")]
from basic_pitch_detector import load_model, predict_notes, suppress_weak_octaves
from evaluate import assign_phrase, metrics, score_text


def reference(path):
    document = json.loads(path.read_text())
    annotations = document["annotations"]
    notes = []
    for layer in annotations:
        if layer["namespace"] == "tempo":
            bpm = layer["data"][0]["value"]
        if layer["namespace"] == "note_midi":
            notes.extend(dict(time=n["time"], duration=n["duration"], midi=int(n["value"]))
                         for n in layer["data"])
    return notes, bpm, document["file_metadata"]["duration"]


def run(data, output, download):
    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    model = load_model()
    records, manifest = [], {}
    for index in range(1, 11):
        key = f"{index:02d}"
        split = "diagnostic" if index == 1 else "dev" if index <= 4 else "test-1" if index <= 7 else "test-2"
        for extension in ("wav", "jams"):
            name = key + "." + extension
            path = data / name
            if download and not path.exists():
                urlretrieve(f"https://zenodo.org/api/records/11406378/files/{name}/content", path)
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        raw, rate = sf.read(data / (key + ".wav"), dtype="float32", always_2d=True)
        if rate != 48000:
            raise ValueError("Expected EGSet12 v1 at 48 kHz")
        audio = resample_poly(raw[:, 0], 1, 4)
        audio_path = output / (key + ".wav")
        sf.write(audio_path, audio, 12000, subtype="FLOAT")
        truth, bpm, duration = reference(data / (key + ".jams"))
        notes = predict_notes(audio_path, model, filter_octaves=False)
        for name, events in (("default", notes), ("filtered", suppress_weak_octaves(notes))):
            positions, warnings = assign_phrase(events)
            records.append(dict(take=key, split=split, config=name,
                                **metrics(truth, positions, bpm, duration)))
            (output / (key + "-" + name + ".txt")).write_text(
                score_text(positions, warnings, bpm, duration, "EGSet12 " + key))
        print(key, "complete", flush=True)
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "source-sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.download)
