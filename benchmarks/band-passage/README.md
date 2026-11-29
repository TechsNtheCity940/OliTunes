# Thirty-second rhythm guitar benchmark

The custom detector adds more incorrect notes than the released detector on EGSet12 piece 01. Basic Pitch gives the closest export. All three fail the ten-measure play-as-written test on both scored inputs. No human play-through has been performed. The default app detector stays at the release baseline.

## Scored exports

Each row uses the same 92 annotated notes, 30 seconds, 80 BPM, four beats per bar, standard tuning, zero capo, shared phrase mapper and text renderer. The recordings were used for inference only. Each missed or extra attack counts once. A matched pitch and onset earns one timing error if its end or grid placement falls outside the existing benchmark tolerance. Counts are diagnostic estimates, not measured human edits. Equivalent pitch on another string earns credit. A zero-error measure passes this metric only.

| Input | Engine | Missed | Extra | Estimated errors | Measures with zero estimated errors |
|---|---|---:|---:|---:|---:|
| Guitar alone | Released | 19 | 97 | 139 | 0/10 |
| Guitar alone | Custom | 19 | 206 | 243 | 0/10 |
| Guitar alone | Basic Pitch | 3 | 27 | 42 | 1/10 |
| Guitar with recorded backing | Released | 34 | 439 | 517 | 0/10 |
| Guitar with recorded backing | Custom | 16 | 745 | 826 | 0/10 |
| Guitar with recorded backing | Basic Pitch | 8 | 79 | 126 | 0/10 |

EG01-reference.txt comes from the published per-string annotations. Every engine export is untouched. In the backed condition, recorded drums and bass from the Grunge session are summed at their original relative levels, adjusted together to the same RMS as EG01, then overlaid. The parts come from different performances and are not tempo- or key-aligned. This is an interference stress test. Reference annotations were used only to score the output and render the separate reference file.

## Same-session full mix

The separate Grunge inputs contain the first 30 seconds of the S03 distorted guitar and the sum of all five recorded sources from that same session, including the second distorted guitar. The benchmark uses mono at 12 kHz. The 110 BPM grid is approximate, begins at the file start and is not a verified bar alignment. Standard tuning and zero capo are rendering assumptions. The collection supplies no verified tab for S03. Attack counts are solely a diagnostic and cannot establish which engine played the proper rhythm guitar part.

| Engine | S03 alone, exported attacks | Full mix, exported attacks |
|---|---:|---:|
| Released | 560 | 600 |
| Custom | 702 | 1,016 |
| Basic Pitch | 158 | 75 |

## Reproduce

Use the Python dependencies and checkpoint specified in ../guitarset/README.md. Download the following three files into one directory.

| Local file | Source | SHA-256 |
|---|---|---|
| 01.wav | https://zenodo.org/api/records/11406378/files/01.wav/content | f7d5bd85dfaf4e5262599cc5b07ff40ced6516690698021f16e1ce23a80d791d |
| 01.jams | https://zenodo.org/api/records/11406378/files/01.jams/content | a8d8741567cf5247b878800dc78ad9a6f5add784d01f2c1a7328e59d650f5ee1 |
| grunge.npz | https://huggingface.co/datasets/kwatcharasupat/musdb25/resolve/main/MusicDelta_Grunge/raws.npz | 68688380383c21f3aae80a07f2fed9053c4241963c5ec08e8d77e9ea2ac1ae36 |

Run `python benchmarks/band-passage/run.py INPUT_DIR OUTPUT_DIR` from the repository root. It writes four WAV inputs, the untouched .txt exports, the EG01 reference and the event scores. Full precision floats are retained in the intermediate WAV inputs. The Grunge outputs are research examples.

EGSet12 is by Hegel Pedroza, Wallace Abreu, Ryan Corey and Iran Roman, DAFx 2024, CC BY 4.0. Original score, tablature and audio: https://zenodo.org/records/11406378 . Grunge is by Music Delta and David Stone, produced by Mike Tierney. Multitrack recreation: https://huggingface.co/datasets/kwatcharasupat/musdb25 . The MUSDB25 collection restricts use to noncommercial research and education. Original audio is fetched separately.
