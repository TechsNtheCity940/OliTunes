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
