"""Compare frozen detectors on an annotated passage and a real multitrack session."""
import argparse
import json
import sys
from pathlib import Path

import basic_pitch
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from basic_pitch.inference import Model, predict
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guitarset"))
from evaluate import assign_phrase, melody_notes, metrics, score_text
from acoustic_frames import load_detector, predict_notes


def annotated_guitar(folder):
    raw, rate = sf.read(folder / "01.wav", dtype="float32", always_2d=True)
    if rate != 48000:
        raise ValueError("Expected EGSet12 v1, recorded at 48 kHz")
    annotations = json.loads((folder / "01.jams").read_text())["annotations"]
    reference = []
    for layer in annotations:
        if layer["namespace"] == "note_midi":
            string = 5 - int(layer["annotation_metadata"]["data_source"])
            for event in layer["data"]:
                pitch = int(event["value"])
                reference.append(dict(time=event["time"], duration=event["duration"],
                                      midi=pitch, string=string,
                                      fret=pitch - (64, 59, 55, 50, 45, 40)[string]))
    return resample_poly(raw[:, 0], 1, 4), sorted(reference, key=lambda n: n["time"])


def session_stems(folder):
    with np.load(folder / "grunge.npz", allow_pickle=False) as archive:
        return {key: resample_poly(archive[key][:, :30 * 44100].mean(axis=0), 40, 147
                                  ).astype("float32") for key in archive}


def basic_model():
    model = Model.__new__(Model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model.model_type = Model.MODEL_TYPES.ONNX
    model.model = ort.InferenceSession(str(basic_pitch.ICASSP_2022_MODEL_PATH), options,
                                       providers=["CPUExecutionProvider"])
    return model


def run(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    custom = load_detector(HERE.parent / "guitarset/acoustic-v1.pt")
    basic = basic_model()
    guitar, truth = annotated_guitar(folder)
    stems = session_stems(folder)
    backing = stems["bass/S02"] + stems["drums/S01"]
    # Equal RMS over the passage; preserve the relative drum and bass levels.
    backing *= np.linalg.norm(guitar) / np.linalg.norm(backing)
    conditions = [
        ("EG01-isolated", guitar, truth, 80),
        ("EG01-with-recorded-backing", guitar + backing, truth, 80),
        ("Grunge-S03", stems["other/S03"], None, 110),
        ("Grunge-full-mix", sum(stems.values()), None, 110),
    ]
    scores = {}
    for condition, audio, reference, bpm in conditions:
        audio_path = out / (condition + ".wav")
        sf.write(audio_path, audio, 12000, subtype="FLOAT")
        duration = len(audio) / 12000
        if reference is not None:
            (out / "EG01-reference.txt").write_text(score_text(reference, [], bpm, duration, "EGSet12 01"))
        for engine in ("released", "custom", "basic"):
            if engine == "released":
                notes = melody_notes(audio, 12000)
            elif engine == "custom":
                notes = predict_notes(custom, audio, 12000)
            else:
                _, _, events = predict(audio_path, basic)
                notes = [dict(time=float(a), duration=float(b-a), midi=int(p)) for a,b,p,*_ in events]
            positions, warnings = assign_phrase(notes)
            name = condition + "-" + engine
            (out / (name + ".txt")).write_text(score_text(positions, warnings, bpm, duration, condition))
            scores[name] = dict(attacks=len(positions), warnings=len(warnings))
            if reference is not None:
                scores[name].update(metrics(reference, positions, bpm, duration))
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
