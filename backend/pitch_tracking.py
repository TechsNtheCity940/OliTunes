import numpy as np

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


