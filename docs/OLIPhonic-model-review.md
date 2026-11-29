# O.L.I.Phonic v0.4 engineering review

Reviewed `backend/models/O.L.I.Phonic_model.py` at OliTunes commit `50f9a37865213bff3b362aced4d56c046d5638e5`. The local learning player uses its own pitch tracker, phrase mapper and renderer. Its browser tests do not establish accuracy for this experimental model.

## What runs

As checked in, Python stops at line 374 with an unterminated string literal. This blocks every entry point, including training and self-test. For the probes below I repaired only that newline in a disposable copy. The reviewed source is preserved. With an explicit tempo the NumPy code can read ordinary 16-bit mono/stereo PCM, estimate a single periodic pitch, find legal fretboard positions, construct events and serialize MusicXML. Those are reusable components. Creating an output file does not verify its musical timing.

| Probe | Observed result | Interpretation |
|---|---|---|
| Compile original file | SyntaxError at line 374 | No checked-in CLI command runs as written. |
| Built-in A4/E4 test after newline repair | A4 passed. E4 was string 5 fret 5 rather than expected string 6 fret 0. | Both E4 fingerings are pitch-correct. The fifth-fret preference disagrees with the test's open-string policy. |
| One second of continuous 440 Hz, default analysis settings | 18 events | The merge compares each frame with the group's start. A sustained tone is repeatedly retriggered after about 50 ms. |
| Automatic tempo, NumPy 2.3.5 | AttributeError on ndarray.ptp | Explicit tempo bypasses this. Short inputs can also leave the envelope or tempo search empty. |
| Default multi-resolution STFT on one second at 44.1 kHz | IndexError on transpose | Flattening the frequency and time axes produces a rank-two tensor. The encoder expects three dimensions. |
| Isolate the remaining Torch graph using a correctly shaped, waveform-dependent test feature tensor | With identical target prefix in evaluation mode, changing audio to zeros changed logits by exactly 0.0. Backpropagating token loss gave zero encoder parameters a gradient. | Training is disconnected from audio even after repairing spectrogram shape. |
| Write GP5 with PyGuitarPro 0.11 | AttributeError on GuitarStringList | The optional import succeeds. The writer still fails against this version. |

## Audio, representation and playability

**Input and pitch, lines 145–230.** Stereo is averaged. Other multichannel layouts are not handled correctly. The loader builds a large unpack format and Python sample tuple for the entire file. Per-frame autocorrelation selects one lag. It cannot output two simultaneous fundamentals, distinguish guitars from vocals, or identify a muted onset reliably. Frames below a fixed amplitude threshold disappear, and the note list has no explicit offsets. The 70 Hz search floor excludes low open pitches on many extended-range tunings.

**Timing, lines 181–201 and 233–265.** The envelope autocorrelation estimates one BPM. The tempo map contains one entry. Durations extend to the next retained onset, so an intervening rest can become sustain. The final note receives a default duration. Bar length uses numerator × seconds per beat without adjusting for denominator. Notes crossing bars are neither split nor tied. There is no downbeat tracker, pickup handling or tempo-change inference.

**Fingering and event contract, lines 51–141.** The declarative score carries time, duration, string, fret, pitch, voice and technique. Validation checks pitch consistency, ordering and allowed technique names. Assertions disappear under optimized Python. Validation accepts six to eight strings but does not rule out two overlapping notes on one string, unreasonable hand spans or inaccurate durations. The greedy mapper minimizes distance from the previous note and silently skips out-of-range pitches. String 1 means the lowest string here. The web score uses index 0 for the highest string. Conversion needs an explicit adapter and round-trip tests.

**Vocabulary.** The presence of bend, tapping or vibrato names means the format can represent those labels. Neither training samples nor inference establish recognition. Pitch tokens cover MIDI 40–99. Drop D's open D2 is MIDI 38. The neural constructor slices a six-string standard tuning, so asking for seven strings adds token capacity without an actual seventh open pitch. The target builder emits two duration categories using seconds and ignores explicit onset times, rests, chord membership and the beat token. Two passages with different rhythms can have identical training targets.

## Neural and training paths

**Feature extractor, lines 382–393.** For the default FFTs, each spectrogram has shape [batch, frequency, frames]. Concatenating frequency bins directly and then transposing yields [batch, frames, 3587]. The stored sample-rate value does not resample arbitrary input. Chunking and normalization must agree between training and inference.

**Attention and encoder, lines 395–439.** The code has rotary positions, residual blocks, and onset, pitch and technique heads. The optional string, pitch and technique biases are broadcast as one constant per query row. Softmax over keys cancels those constants. The normal forward path never supplies those IDs. The heads are computed and discarded. There are no target losses for them. Dense attention scales quadratically with audio frames, so a whole-song encoder pass is impractical. A five-minute 44.1 kHz file at hop 512 produces roughly 25,840 frames, or about 5.3 billion attention-score elements across eight heads for one layer and one sample, before gradients.

**Decoder and objective, lines 441–463.** A causally masked decoder reads shifted ground-truth tokens. It receives no encoder memory or audio-conditioned inputs. Next-token cross-entropy can improve by learning tab grammar and scale statistics. A smaller loss cannot establish that it heard the performance. The decoder also has a fixed 2,048-token positional table. There is no generation loop or token-to-timed-score decoder.

**Inference, lines 481–501.** The checkpoint branch constructs a model, loads weights and calls eval. It never calls the model on the waveform. The returned notes, timing and tab come from NumPy. Passing a checkpoint cannot improve transcription through this function.

**Data and evaluation, lines 580–658.** The synthetic trainer creates 64 short scale licks. Its plucked-string oscillator depends on pitch and duration, while the target string is randomly selected from legal locations. Two fingerings for a pitch have no string-specific acoustic evidence in that generator. All techniques are labeled none. The training loop performs optimizer steps but includes no validation split, held-out guitarist, checkpoint save, transcription metric or reproducible seed. The demo exports the generated labels directly. It is not a transcription evaluation.

## Export correctness

- **Text, lines 353–376.** After syntax repair, positions use a fixed 32 characters per second, independent of BPM. Output spans the full song width. Hard-coded reversed labels misidentify the interior strings, alternate tunings are mislabeled, and seven/eight-string output truncates to six rows. Adjacent multi-digit frets can overwrite. Use the learning player's measure renderer via a tested score adapter.
- **MusicXML, lines 276–324.** Pitch spelling and basic XML elements are implemented. Duration conversion hard-codes two quarter notes per second, correct only at 120 BPM. Written note type can disagree with duration. Events serialize sequentially without rest insertion, chord grouping or ties. Staffing is fixed to six lines and technical string numbering passes through the internal low-first convention. Validate round trips in a notation reader with rests, chords, alternate tuning and a non-120 tempo.
- **Guitar Pro, lines 326–349.** The installed writer fails during model construction. One beat per event also loses simultaneous onsets. Rebuild using the library's supported object model and require re-import equality for strings, frets and timing.
- **CLI reliability.** The main transcription handler prints caught exceptions and returns normally. Automation can receive a successful exit status after a failed export. The three formats lack a shared conformance suite.

## What is achievable

| Product goal | Feasibility and dependency |
|---|---|
| Editable practice tab from an isolated melody | The pitch/fret math and event contract are useful now. Repair segmentation and measure timing. Compare the result with the shipping baseline on labeled guitar recordings. |
| Polyphonic notes and playable chord suggestions | Achievable with a supervised multi-pitch/onset/offset representation and constrained, sequence-aware fingering. Use alternate valid fingerings in evaluation. The present autocorrelation detector cannot supply chord tones. |
| Train an audio-conditioned model | Fix tensor shape, pass encoder memory to a cross-attending decoder or use a simpler framewise prediction model. Add real timing targets, chunking with overlap, inference decoding and checkpoint round trips. Start with pitch and onset before technique labels. |
| Recover bends, slides, palm muting and individual guitar parts | Needs appropriate labeled performances, continuous pitch contours for expressive techniques, and instrument/part separation. The file provides label names and some scaffolding. It supplies no measured capability for these tasks. |
| Reproduce exactly where a guitarist played a note from a mastered stereo recording | Frequently underdetermined. The same pitch can be played on multiple strings, and layered guitars can mask each other. Deliver playable alternatives, expose uncertainty, and let the learner correct a passage. |

**Acceptance order.** First compile and run a fixed-tempo note/rest/chord export suite. Next verify feature shape and that changing audio changes predictions with a fixed token prefix, and that the encoder receives gradients. Overfit a tiny paired dataset as a wiring test, save and reload weights, then generate events with no teacher-forced tokens. Finally compare against the current detector on held-out clean, distorted and mixed recordings. Report note-onset F1, duration error, playable-string conflicts, per-technique scores where labels exist, and runtime per minute of audio. Stratify results by recording and avoid placing performances of the same song in both training and evaluation.
