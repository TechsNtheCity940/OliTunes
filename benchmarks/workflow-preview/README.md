# Basic Pitch workflow preview

The same 30-second EGSet12 01 guitar recording was uploaded through the web form twice at 80 BPM in standard tuning. Both downloaded files matched the displayed tabs byte for byte. No edits were made.

| Engine | Missed notes | Extra notes | Estimated errors | Measures with zero estimated errors |
|---|---:|---:|---:|---:|
| OliTunes | 19 | 97 | 139 | 0/10 |
| Basic Pitch preview | 3 | 27 | 42 | 1/10 |

EGSet12 06 contains 390 annotated notes. Basic Pitch missed 186 in its raw pitch and onset output, and the mapped tab missed 188. Fingering discarded 24 predictions, of which 22 were extra events by this metric. The detector accounts for most missed matches.

The table below compares Basic Pitch on the same annotated take with and without recorded accompaniment. Demucs reduced extra events by 29 and increased missed notes by 20 on this example. Each mixed result had errors in every measure. The isolated recording remains the strongest result measured here.

| EGSet12 01 input | Missed | Extra | Estimated errors |
|---|---:|---:|---:|
| Original isolated guitar | 3 | 27 | 42 |
| Guitar plus recorded bass and drums | 7 | 79 | 126 |
| Demucs guitar stem from that mix | 27 | 50 | 85 |

The backing tracks are drawn from a separate session and overlaid at equal RMS before peak normalization. Treat the result as a controlled interference test. Reference notes come from the EGSet12 per-string annotations. Scores use pitch and onset matching within 50 ms, with additional offset and grid checks. Human playability still needs independent review. Basic Pitch uses its default decoder settings in the preview.

## Reproduce

Install the Basic Pitch dependencies from the repository README. Download 01.wav, 01.jams, 06.wav and 06.jams from [EGSet12 v1](https://zenodo.org/records/11406378) into DATA_DIR. For the backing test, also install Demucs as described in the repository README and download [MUSDB25 MusicDelta_Grunge](https://huggingface.co/datasets/kwatcharasupat/musdb25/resolve/main/MusicDelta_Grunge/raws.npz) as grunge.npz in DATA_DIR. The benchmark uses the matching annotated guitar throughout the isolation and separation comparison.

```sh
python benchmarks/workflow-preview/audit.py DATA_DIR results.json
python benchmarks/workflow-preview/audit.py DATA_DIR results.json --separation
```

The published separation run used Demucs 4.1.0 and PyTorch and torchaudio 2.5.1 CPU. EGSet12 is by Hegel Pedroza, Wallace Abreu, Ryan Corey and Iran Roman, DAFx 2024, CC BY 4.0. MusicDelta_Grunge is credited to Music Delta and David Stone, produced by Mike Tierney. The MUSDB25 collection specifies research and educational use.

## Short-note recovery

A second decode with a five-frame minimum proposed additional short notes. The experiment added candidates under 140 ms with sufficient model activation and no same-pitch duplicate or overlap near an existing attack. Both decodes used one inference pass and the same mapper. Among thresholds tested on pieces 02–04, activation .50 yielded 323 estimated errors versus 334 for the baseline. The .50 threshold was fixed before scoring pieces 08–12. Pieces 11–12 were new to this project benchmark. The preview uses the baseline decoder.

| Test pieces 08–12 | Missed notes | Extra notes | Estimated errors | Measures with zero estimated errors |
|---|---:|---:|---:|---:|
| Baseline | 49 | 99 | 296 | 5/77 |
| Short-note recovery | 45 | 102 | 297 | 5/77 |

Piece 06 had zero annotated notes under 128 ms. Of 186 missed raw events at the 50 ms onset tolerance, 173 had annotated durations of at least 250 ms. Widening the diagnostic onset tolerance to 100 ms recovered 18 matches and widening it to 200 ms recovered 27 in total, leaving 159 misses. The candidate changed the final tab from 188 to 185 missed notes and from 321 to 320 estimated errors. Pitch and onset recovery on sustained notes should take priority over minimum-duration tuning for this case.

Download WAV and JAMS pairs for pieces 02, 03, 04, 06 and 08–12 from EGSet12. The script uses the app's mono decoding and resampling pipeline.

```sh
python benchmarks/workflow-preview/short_notes.py DATA_DIR short-notes-results.json
```
