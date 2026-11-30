"""Evaluate whether adding short Basic Pitch events improves untouched tabs."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from basic_pitch.inference import run_inference
from basic_pitch.note_creation import model_output_to_notes
from scipy.optimize import linear_sum_assignment

from audit import RATE, annotations, assign_phrase, decode, load_model, metrics

DEVELOPMENT = ("02", "03", "04")
DIAGNOSTIC = "06"
TEST = ("08", "09", "10", "11", "12")
TEST_THRESHOLD = .5


def notes_at_minimum(output, frames):
    _, events = model_output_to_notes(
        {key: values.copy() for key, values in output.items()},
        onset_thresh=.5, frame_thresh=.3, min_note_len=frames,
    )
    return [dict(time=float(a), duration=float(b - a), midi=int(p), amplitude=float(v))
            for a, b, p, v, *_ in events]


def recover_short_notes(baseline, candidates, threshold):
    return baseline + [
        note for note in candidates
        if note["duration"] < .14 and note["amplitude"] >= threshold
        and not any(
            existing["midi"] == note["midi"]
            and existing["time"] - .05 <= note["time"] <= existing["time"] + existing["duration"] + .025
            for existing in baseline
        )
    ]


def onset_matches(reference, predicted, tolerance):
    matched = set()
    for pitch in {note["midi"] for note in reference}:
        indices = [i for i, note in enumerate(reference) if note["midi"] == pitch]
        onsets = [note["time"] for note in predicted if note["midi"] == pitch]
        if not onsets:
            continue
        delta = np.abs(np.subtract.outer([reference[i]["time"] for i in indices], onsets))
        rows, columns = linear_sum_assignment(np.where(delta <= tolerance, delta, 1e4))
        matched.update(indices[row] for row, col in zip(rows, columns) if delta[row, col] <= tolerance)
    return matched


def run(data):
    model = load_model()
    results = {"scores": [], "piece_06_raw_diagnostics": {}}
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "model-input.wav"
        for take in (*DEVELOPMENT, DIAGNOSTIC, *TEST):
            reference, bpm, length = annotations(data / f"{take}.jams")
            audio, _ = decode(data / f"{take}.wav")
            sf.write(wav, audio, RATE, subtype="FLOAT")
            output = run_inference(wav, model)
            baseline = notes_at_minimum(output, 11)
            shorter = notes_at_minimum(output, 5)
            thresholds = (0, .4, .5, .6, .7, .8, .9) if take in DEVELOPMENT else (TEST_THRESHOLD,)
            for threshold in (None, *thresholds):
                notes = baseline if threshold is None else recover_short_notes(baseline, shorter, threshold)
                mapped, _ = assign_phrase(notes)
                results["scores"].append(dict(take=take, amplitude_threshold=threshold,
                    added_before_fingering=len(notes) - len(baseline), **metrics(reference, mapped, bpm, length)))
            if take == DIAGNOSTIC:
                matches = onset_matches(reference, baseline, .050001)
                results["piece_06_raw_diagnostics"] = {
                    "reference": len(reference),
                    "reference_under_128_ms": sum(n["duration"] < .128 for n in reference),
                    "missed_at_50_ms": len(reference) - len(matches),
                    "missed_at_50_ms_with_duration_at_least_250_ms": sum(
                        n["duration"] >= .25 for i, n in enumerate(reference) if i not in matches),
                    "missed_at_100_ms": len(reference) - len(onset_matches(reference, baseline, .1)),
                    "missed_at_200_ms": len(reference) - len(onset_matches(reference, baseline, .2)),
                }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.data), indent=2) + "\n")
