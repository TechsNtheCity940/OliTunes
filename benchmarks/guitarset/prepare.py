"""Materialize the evaluation audio, string/fret references and readable tabs locally."""
import argparse
import json
from pathlib import Path
import soundfile as sf
from data import recordings, read, bass_drums
from evaluate import score_text


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    dest=parser.parse_args().output
    for split in ("dev","test"):
        for idx,key in enumerate(recordings(split)):
            audio,notes,bpm=read(key)
            for cond in (["isolated","mix"] if idx in (0,3) else ["isolated"]):
                folder=dest/split/(key+"-"+cond)
                folder.mkdir(parents=True,exist_ok=True)
                sf.write(folder/"audio.flac",audio if cond=="isolated" else bass_drums(audio,bpm),12000)
                (folder/"reference.json").write_text(json.dumps(notes,indent=2))
                (folder/"reference.txt").write_text(score_text(notes,[],bpm,len(audio)/12000,key))
