"""Experimental Basic Pitch guitar decoder, evaluated separately from the web release."""
import argparse
from pathlib import Path


def suppress_weak_octaves(notes):
    """Remove a weak, shorter octave sharing a lower note's attack.

    Thresholds were selected on EGSet12 02–04. Amplitude is a model activation,
    not calibrated confidence. True octave voicings can satisfy this rule.
    Compare against the original event list to avoid order-dependent cascades.
    """
    return [note for note in notes if not any(
        lower["midi"] == note["midi"] - 12
        and abs(lower["time"] - note["time"]) <= .06
        and note["duration"] <= lower["duration"] + .05
        and note["amplitude"] < .5 * lower["amplitude"]
        for lower in notes
    )]


def load_model():
    import basic_pitch
    import onnxruntime as ort
    from basic_pitch.inference import Model

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = Model.__new__(Model)
    model.model_type = Model.MODEL_TYPES.ONNX
    model.model = ort.InferenceSession(str(basic_pitch.ICASSP_2022_MODEL_PATH), options,
                                       providers=["CPUExecutionProvider"])
    return model


def predict_notes(path, model, *, filter_octaves=True):
    from basic_pitch.inference import predict

    _, _, events = predict(path, model)
    notes = [dict(time=float(start), duration=float(end-start), midi=int(pitch),
                  amplitude=float(amplitude)) for start, end, pitch, amplitude, *_ in events]
    return suppress_weak_octaves(notes) if filter_octaves else notes


if __name__ == "__main__":
    import soundfile as sf
    from phrase_fingering import TUNINGS, assign_phrase
    from song_score import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("tab", type=Path)
    parser.add_argument("--bpm", type=int, required=True)
    parser.add_argument("--tuning", choices=TUNINGS, default="standard")
    parser.add_argument("--unfiltered", action="store_true")
    args = parser.parse_args()
    if not 30 <= args.bpm <= 300:
        parser.error("BPM must be between 30 and 300")
    notes = predict_notes(args.audio, load_model(), filter_octaves=not args.unfiltered)
    positions, warnings = assign_phrase(notes, args.tuning)
    args.tab.write_text(render(dict(title=args.audio.stem, notes=positions, warnings=warnings,
        bpm=args.bpm, beats=4, tuning=args.tuning, capo=0, part="Guitar",
        duration=sf.info(args.audio).duration)))
