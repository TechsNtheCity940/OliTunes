"""Deterministic player- and progression-disjoint benchmark, GuitarSet v1.1."""
import io
import json
import re
import zipfile
from pathlib import Path
import os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

DATA = Path(os.environ.get("GUITARSET", "/tmp/oli-benchmark"))


def recordings(split):
    with zipfile.ZipFile(DATA/"annotation.zip") as z:
        ids = sorted(Path(n).stem for n in z.namelist() if re.match(r'^\d\d_',n) and n.endswith('.jams'))
    players, progression = {"train":({"00","01","02"},"1"),"dev":({"03","04"},"2"),"test":({"05"},"3")}[split]
    pool = [s for s in ids if s[:2] in players and s.split("-")[0].endswith(progression)]
    if split=="train":
        return pool[::2] + pool[1::4]
    # Fixed before fitting: both playing roles, multiple genres, no ranking by output.
    indexes = [0,5,10,15,20,25,30,35] if split=="dev" else [0,3,6,9,14,17]
    return [pool[i] for i in indexes]


def read(key, seconds=24):
    with zipfile.ZipFile(DATA/"annotation.zip") as z:
        annotations=json.loads(z.read(key+'.jams'))["annotations"]
    with zipfile.ZipFile(DATA/"mic.zip") as z:
        with sf.SoundFile(io.BytesIO(z.read(key+'_mic.wav'))) as f:
            rate=f.samplerate
            x=f.read(min(len(f), rate*seconds),dtype="float32")
    g=gcd(12000,rate)
    x=resample_poly(x,12000//g,rate//g)
    end=len(x)/12000
    truth=[]
    for a in annotations:
        if a["namespace"]=="tempo":
            bpm=a["data"][0]["value"]
        if a["namespace"]!="note_midi": continue
        string=5-int(a['annotation_metadata']['data_source'])
        for n in a["data"]:
            t=n["time"]
            if t<end:
                midi=round(n["value"])
                truth.append(dict(time=t,duration=min(end-t,n["duration"]),midi=midi,
                                  string=string,fret=midi-[64,59,55,50,45,40][string]))
    return x,sorted(truth,key=lambda n:n['time']),bpm


def bass_drums(x,bpm):
    t=np.arange(len(x))/12000
    phase=t%(60/bpm)
    beat=(t*bpm/60).astype(int)
    bass=np.sin(2*np.pi*98*t)*np.exp(-phase*4)
    drums=np.sin(2*np.pi*(55*phase+1.8*(1-np.exp(-phase*35))))*np.exp(-phase*19)
    snare=np.random.default_rng(17).normal(size=len(t))*np.exp(-phase*32)*(beat%2)
    level=np.sqrt(np.mean(x*x))
    return (x+level*(1.35*bass+1.6*drums+.9*snare)).astype('float32')
