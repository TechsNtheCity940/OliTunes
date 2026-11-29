# Guitar transcription decision record

**Keep learning-v0.1.0 as the shipping baseline.** The repaired acoustic model recovers more real notes but adds too many false attacks. The external Basic Pitch reference has the best overall tab edit score in this experiment. The human play-through has not been performed.

## Held-out isolated recordings

Six microphone takes from GuitarSet player 05, progression family 3, 645 annotated events, 76 complete or partial four-beat measures. All detectors use the same fingering mapper. Alternative strings/frets earn full credit for equivalent pitch when the mapper preserves simultaneous strings. The mapper's constraints and the proxy score do not establish at-tempo human playability.

| Detector | Missed | Extra | Pitch/onset F1 | Mean onset error on matches | Estimated edits/measure |
|---|---:|---:|---:|---:|---:|
| Released | 169 | 647 | .538 | 16.3 ms | 13.05 |
| Repaired custom | 77 | 730 | .585 | 17.4 ms | 12.38 |
| Basic Pitch 0.4.0, default ONNX model | 63 | 288 | .768 | 11.1 ms | 6.43 |

Two held-out takes were also mixed with deterministic synthetic bass and drums. Onset F1 was .510 released, .549 custom and .689 Basic Pitch. Estimated edits/measure were 14.73, 14.62 and 8.77. These pairs isolate the effect of added accompaniment. They do not establish separation quality for commercial mixes. Spotify lists GuitarSet among its datasets; held-out status applies to the custom training run, and external pretraining overlap is unknown.

**Drop D control.** A separate eight-second arrangement uses real Drop D electric guitar samples, gated, layered and distorted digitally. It includes four distinct low-D attacks, one held D, rests, a power chord and an arpeggio. The released detector found all four low-D attacks and the sustain. The custom model found none of those low Ds. Across 11 expected events it missed seven and added 90. Basic Pitch missed three and added seven. The acoustic training set consisted of standard-tuned guitar and provided no open-D2 supervision. This probe is a constructed rhythm control, not an unedited live metal performance or a verified palm-muted performance.

## Reproduce

Use Python 3.12, CPU torch 2.5.1, numpy, scipy, soundfile. For Basic Pitch we used basic-pitch 0.4.0 with the bundled ONNX weights, onnxruntime, librosa 0.10.2.post1, pretty_midi, resampy 0.4.2 and setuptools below 81. Install Basic Pitch with optional backends as appropriate to your platform. Use the checkpoint committed beside this file for the exact scored candidate.

Download GuitarSet v1.1.0 from https://zenodo.org/records/3371780. Put annotation.zip (MD5 b39b78e63d3446f2e54ddb7a54df9b10) and audio_mono-mic.zip (MD5 275966d6610ac34999b58426beb119c3, rename to mic.zip) in the directory designated by GUITARSET. Cite Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello. The dataset is CC BY 4.0. Excerpts are resampled to 12 kHz, capped at 24 seconds and paired with pitch, time, duration and string labels from JAMS. The tabs are annotation-derived; no independent musician certified them.

Run the following scripts from the repository root:

- `python benchmarks/guitarset/train.py` trains the frame model for 320 optimizer steps, using the first 16 seconds of 45 performances from players 00–02 and progression family 1. The dev list uses eight takes from players 03–04/family 2; the test list uses six from player 05/family 3. No test score selected the checkpoint or thresholds. These are distinct arrangement families, not guaranteed disjoint harmonic content.
- `python benchmarks/guitarset/evaluate.py release`, then `basic` and `custom`, produce per-take JSON. These calls evaluate 14 original excerpts and four matched mixes. Every engine sees the same decoded samples and score mapper. The returned count is after mapping, so dropped/unplayable predicted notes do not appear as tab attacks.
- `python benchmarks/guitarset/drop_d.py` runs the separate Drop D control, sourcing Parker Fly open strings from cluesurf/wavebase commit 0c7183fd66fb68e5343d37f2eeebdf40cc7c570e. The control's reference events are defined in that script. https://github.com/cluesurf/wavebase
- `python benchmarks/guitarset/prepare.py output-directory` generates the FLAC clips, exact note references and text tabs. The keyed JSON includes per-measure estimated edits. A missed or added note counts once; a matched note needs one timing correction if its sixteenth grid cell differs or its end differs by more than max(50 ms, 20% of annotated duration). Substituting one pitch can count as one deletion and one insertion. Pitch matching maximizes cardinality within 50 ms before minimizing onset error. These are proxy edits rather than listener judgments.
- `python backend/models/O.L.I.Phonic_model.py transcribe --wav recording.wav --use_torch --ckpt benchmarks/guitarset/acoustic-v1.pt --tempo 120 --txt result.txt` runs actual checkpoint inference. This CLI accepts 16-bit PCM WAV. Run `python backend/models/test_acoustic_wiring.py` to verify acoustic dependence, gradient flow, checkpoint inference, sustain and rests.

## Architecture and decision

The old token experiment now keeps time in its multi-resolution spectrogram and cross-attends to acoustic memory. A fixed prefix produces different logits for different audio, and token loss reaches the encoder. Separately, the **scored model** is a smaller pitch-conditioned acoustic encoder with trainable convolution, phrase context and two supervised outputs per pitch (active and attack). It is trained on real timed notes, saved, reloaded and decoded without reference tokens. The synthetic token trainer is not the evaluated detector. The NumPy CLI now uses measured segment ends, resets across rests, and has a conservative reattack rule. The released web detector and release asset stay pinned for comparison.

Open **blind-playthrough.zip**, extract, and open player.html. Try the three unlabeled tabs against the same recording, change speed, loop a measure and download observations. A guitarist should record the measure, beat, error, correction and whether an alternate fingering keeps the notes ringing at tempo. Leave the default engine in place until that review and a fresh unseen electric-guitar evaluation support a change.
