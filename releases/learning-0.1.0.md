# OliTunes Learning 0.1.0

Local learning release for WAV, FLAC and MP3. The downloadable ZIP contains the built web app, Python server, practice fixture, setup instructions and model engineering review. Install the Python requirements, start the server and use a browser on the same computer.

## Verification

A 3:02 synthetic recording repeated a known riff over 91 measures. Chromium uploaded FLAC and MP3 versions, played and looped the final measure at half speed, edited a fret and downloaded the corrected score. The MP3 ran in combined-mix mode. This exercises whole-song transport and playback. It does not measure accuracy on commercial recordings.

The following diagnostic used five known guitar onsets in a two-second fixture. A match required the correct MIDI pitch and onset within 50 ms. These small counts are diagnostic, not general accuracy estimates.

| Input | Matches | Extra events | Missed events |
|---|---:|---:|---:|
| Isolated synthesized guitar | 5 | 0 | 0 |
| Same performance through tanh distortion | 5 | 2 | 0 |
| Same performance mixed with synthetic bass and percussion | 3 | 2 | 2 |
| Demucs guitar stem extracted from that mix | 0 | 0 | 5 |

The separator produced a valid stem that yielded no detected notes on this fixture. Use a supplied isolated stem when available. Tempo and meter are user-set and stay constant throughout the song. Chord tones, downbeats and separate lead/rhythm parts from mastered recordings still require musical review. No user account or cloud deployment is required.
