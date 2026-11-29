# Weak octave suppression experiment

The experimental decoder removes eight extra attacks across six fresh electric-guitar recordings, with the same missed-note count. It improves one additional measure under the automatic metric. This result supports a small, reviewable candidate. It does not establish an accurate learning product or human playability.

## Evidence

All outputs use Basic Pitch 0.4.0's bundled ONNX model, default inference and the existing common fingering mapper. The filtered candidate removes a note only when a lower octave starts within 60 ms, lasts at least as long within a 50 ms allowance, and has over twice the model activation amplitude. Compare to the original event list, so event ordering cannot change the decision. Model activation is not calibrated confidence. Quiet, intentionally played octaves remain a known risk.

The original EGSet12 01 passage was used for diagnosis. Of its 27 extra exported attacks, 17 occur an octave above an annotated sounding pitch, seven occur on the same pitch during a sustain, and three have other pitch/timing disagreements. These categories describe annotation relationships. Listening or expert annotation is needed to establish the acoustic cause. See 01-extra-event-audit.json. The conservative filter leaves this passage's 27 extras unchanged.

Three separate pieces, 02–04, were used for development. Six fixed Basic Pitch configurations were evaluated. A higher frame threshold plus shorter note minimum reduced development errors but increased test errors, from 396 to 409 on pieces 05–07. The threshold experiment was rejected. Threshold-experiment.json retains every row.

The octave filter was then selected on 02–04. Of eight fixed ratio/time choices, ratio .5 and 60 ms gave the smallest error total among candidates that did not increase missed notes. This chose the conservative setting over the identical-scoring 120 ms option. Pieces 05–07 were already exposed by the threshold experiment and are a second check. Pieces 08–10 were newly reserved for this candidate. The filter was fixed before inspecting their scores. The six configurations were evaluated on 05–07 in the first run, but only development scores selected the initial threshold candidate.

| Evaluation | Decoder | Missed | Extra | Estimated errors | Measures with zero estimated errors |
|---|---|---:|---:|---:|---:|
| Development 02–04 | Default | 138 | 76 | 319 | 5/41 |
| Development 02–04 | Filtered | 137 | 70 | 313 | 6/41 |
| First test 05–07 | Default | 196 | 116 | 396 | 7/42 |
| First test 05–07 | Filtered | 196 | 111 | 391 | 8/42 |
| Fresh test 08–10 | Default | 20 | 54 | 166 | 3/37 |
| Fresh test 08–10 | Filtered | 20 | 51 | 163 | 3/37 |

Combined test extras fall from 170 to 162 (4.7%). Misses remain 216. Total estimated errors fall from 562 to 554 (1.4%). Measures with zero estimated errors rise from 10 to 11 out of 79. All recordings are by the same professional performer. Broader generalization, full mixes, bends, palm muting and human playability need further evaluation. Piece 06 remains particularly poor. Tests are held out from this experiment's parameter selection, and external Basic Pitch training overlap is unknown.

The existing recorded-string Drop D probe retained the same four low-D attacks and 1.35-second decoded sustain. Its score remains three misses, seven extras and 14 estimated errors. The first attack is still late by 81 ms. The probe is assembled from samples. The filter preserves its repeated notes but does not repair its timing. See probe-results.json and ../guitarset/drop_d.py.

Measure counts use the annotated performance duration. Inference includes the complete recording and its trailing decay. Predicted events past the annotation span contribute to the final measure. Scores compare exact pitches within 50 ms after mapping. One missed or added attack counts once. A matched event needs one timing correction if its grid cell differs or its offset differs by more than max(50 ms, 20% of reference duration). Equivalent pitches on different strings earn credit. A zero-error measure passes this automatic metric only. Sixteenth-note rendering and inferred fingering also need independent musician evaluation. The .txt files are untouched exports.

## Use and reproduce

Use the environment described in ../guitarset/README.md, including Basic Pitch 0.4.0 and its ONNX runtime. The experimental decoder is a separate CLI.

```sh
python backend/basic_pitch_detector.py riff.wav riff.txt --bpm 120
python backend/basic_pitch_detector.py riff.wav baseline.txt --bpm 120 --unfiltered
python benchmarks/false-attacks/run.py DATA_DIR OUTPUT_DIR --download
```

The final command downloads EGSet12 v1 pieces 01–10, resamples to mono 12 kHz, runs both decoders through the common mapper, and writes WAV inputs, text exports, checksums and scores. Source-sha256.json pins the exact inputs. Results.json contains per-piece, per-measure scores. Octave-dev.json contains the development sweep. No training or fine-tuning is performed. The web release has not been certified with this experimental decoder.

Audio and annotations are EGSet12 by Hegel Pedroza, Wallace Abreu, Ryan Corey and Iran Roman, DAFx 2024, CC BY 4.0. https://zenodo.org/records/11406378 . The dataset provides twelve original solo performances recorded through a guitar amplifier. The reference timestamps and pitches come from its per-string JAMS files.
