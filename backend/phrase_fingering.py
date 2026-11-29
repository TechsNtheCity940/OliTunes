"""Assign detected pitches to a six-string guitar. String 0 is high E in text tabs."""
from math import isfinite, log2

TUNINGS = {"standard": (64, 59, 55, 50, 45, 40), "drop-d": (64, 59, 55, 50, 45, 38)}
BEAM_WIDTH = 48
MAX_FRET = 24


def sounding_pitch(note):
    if "midi" in note:
        value = float(note["midi"])
        if isfinite(value) and value.is_integer():
            return int(value)
    hz = float(note.get("frequency", 0))
    if isfinite(hz) and hz > 0:
        return round(69 + 12 * log2(hz / 440))
    raise ValueError("missing pitch")


def assign_phrase(notes, tuning="standard", capo=0):
    """Return playable positions and timed warnings. Frets are relative to the capo."""
    if tuning not in TUNINGS or type(capo) is not int or not 0 <= capo <= MAX_FRET:
        raise ValueError("Use standard or drop-d tuning and a capo between 0 and 24.")
    events, warnings = [], []
    for index, note in enumerate(notes):
        try:
            start, duration = float(note["time"]), float(note["duration"])
            pitch = sounding_pitch(note)
            if not all(map(isfinite, (start, duration, start + duration))) or start < 0 or duration <= 0:
                raise ValueError("invalid timing")
        except (KeyError, TypeError, ValueError, OverflowError):
            warnings.append({"index": index, "reason": "Missing or invalid pitch or timing"})
            continue
        events.append((start, pitch, index, duration))
    events.sort()
    # Keys capture everything that affects future choices. Backpointers avoid
    # copying the entire phrase each time a candidate is expanded.
    beam = {((), 0): ((0, 0.0), None)}
    for start, pitch, index, duration in events:
        candidates = {}
        options = [(s, pitch - base - capo) for s, base in enumerate(TUNINGS[tuning])
                   if 0 <= pitch - base - capo <= MAX_FRET - capo]
        for (held, anchor), ((missed, effort), history) in beam.items():
            active = tuple(x for x in held if x[2] > start + 1e-9)
            occupied = {s for s, _, _ in active}
            moves = [(active, anchor, (missed + 1, effort), None)]
            for string, fret in options:
                if string in occupied:
                    continue
                grip = sorted((*active, (string, fret, start + duration)))
                pressed = [f for _, f, _ in grip if f]
                span = max(pressed) - min(pressed) if pressed else 0
                if span > 4:
                    continue
                position = min(pressed) if pressed else anchor
                cost = effort + abs(position - anchor) + span * span + fret / 20
                moves.append((tuple(grip), position, (missed, cost), (string, fret)))
            for grip, position, cost, choice in moves:
                key = (grip, position)
                if key not in candidates or cost < candidates[key][0]:
                    candidates[key] = (cost, (history, index, choice))
        beam = dict(sorted(candidates.items(), key=lambda pair: pair[1][0])[:BEAM_WIDTH])

    _, history = min(beam.values(), key=lambda item: item[0])
    assigned = []
    while history:
        history, index, choice = history
        note = notes[index]
        if choice is None:
            warnings.append({"index": index, "time": float(note["time"]),
                             "reason": "No playable position found under current fingering constraints"})
        else:
            string, fret = choice
            assigned.append(dict(note, string=string, fret=fret))
    return assigned[::-1], sorted(warnings, key=lambda warning: warning["index"])
