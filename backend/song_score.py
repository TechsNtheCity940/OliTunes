"""Render a performance on a shared sixteenth-note grid; preserve dense attacks."""
from collections import defaultdict
from math import ceil, floor

from phrase_fingering import TUNINGS


def render(score):
    beat = 60 / score["bpm"]
    beats = score["beats"]
    step = beat / 4
    labels = ["e", "B", "G", "D", "A", "D" if score["tuning"] == "drop-d" else "E"]
    count = max(1, ceil(score["duration"] / (beats * beat)))
    slots = defaultdict(list)
    for note in score["notes"]:
        tick = min(count * beats * 4 - 1, floor(note["time"] / step + .5))
        slots[tick].append(note)
    ticks = beats * 4
    lines = [score["title"], f"Tuning (low to high): {' '.join(labels[::-1])}   Capo: {score['capo']}",
             f"{score['bpm']} BPM   {beats}/4   Each grid position = one sixteenth",
             "Numbers = attack   ~ = sustain   - = empty grid   / = successive attacks within a cell", score["part"], ""]
    if not score["notes"]:
        lines.append("No notes detected.")
    held_until = [0.] * 6
    bars_per_line = 2 if beats <= 4 else 1
    for first in range(0, count, bars_per_line):
        rows = [[] for _ in range(7)]
        for bar in range(first, min(first + bars_per_line, count)):
            for pos in range(ticks):
                tick = bar * ticks + pos
                attacks = [[] for _ in range(6)]
                for n in slots.get(tick, ()):
                    attacks[n["string"]].append(str(n["fret"]))
                    held_until[n["string"]] = n["time"] + n["duration"]
                cells = ["/".join(a) if a else "~" if held_until[s] > tick * step + .001 else "-"
                         for s, a in enumerate(attacks)]
                width = max(2, max(map(len, cells)) + 1)
                rows[0].append((str(pos // 4 + 1) if pos % 4 == 0 else "").ljust(width))
                for row, cell in zip(rows[1:], cells):
                    row.append(cell.ljust(width, "-" if cell != "~" else "~"))
            for row in rows:
                row.append("|")
        lines.append(f"Measure {first + 1}   {first * beats * beat:.2f}s")
        lines.extend(f"{label}|{''.join(row)}" for label, row in zip([" ", *labels], rows))
        lines.append("")
    if score["warnings"]:
        lines.append("Passages to review")
        lines.extend(f"{w['time']:.2f}s  {w['reason']}" for w in score["warnings"])
    return "\n".join(lines) + "\n"


def edit_note(score, index, string, fret):
    if not 0 <= index < len(score["notes"]) or not 0 <= string < 6 or not 0 <= fret <= 24 - score["capo"]:
        raise ValueError("Choose a valid note, string and capo-relative fret.")
    note = score["notes"][index]
    for i, other in enumerate(score["notes"]):
        if i != index and other["string"] == string and max(other["time"], note["time"]) < min(
                other["time"] + other["duration"], note["time"] + note["duration"]) - 1e-8:
            raise ValueError("This string is already ringing during that note.")
    note.update(string=string, fret=fret, midi=TUNINGS[score["tuning"]][string] + score["capo"] + fret)
