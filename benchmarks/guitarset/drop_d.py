"""Controlled Drop D attack/sustain probe assembled from recorded electric strings."""
import hashlib
import json
from math import gcd
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from evaluate import HERE, metrics, assign_phrase, melody_notes
from data import DATA
from acoustic_frames import load_detector,predict_notes

REV="0c7183fd66fb68e5343d37f2eeebdf40cc7c570e"

def sample(string,name,take):
    stem=f"string-{string}-note-{name}-fret-00-{take}.wav"
    path=DATA/stem
    if not path.exists():
        urlretrieve(f"https://media.githubusercontent.com/media/cluesurf/wavebase/{REV}/base/guitar/parker-fly/string-{string}/{stem}",path)
    raw,rate=sf.read(path,always_2d=True)
    x=resample_poly(raw.mean(axis=1),12000//gcd(rate,12000),rate//gcd(rate,12000))
    start=np.flatnonzero(abs(x)>.03*np.max(abs(x)))[0]
    return x[start:]/max(abs(x))

def make_probe():
    x=np.zeros(8*12000);ref=[]
    def add(t,d,midi,s,name,take):
        n=round(d*12000)
        sig=sample(s,name,take)[:n].copy()
        sig[-120:]*=np.linspace(1,0,120)
        i=round(t*12000);x[i:i+n]+=.32*sig
        ref.append(dict(time=t,midi=midi,duration=d))
    for i in range(4):add(i*.25,.16,38,6,'D2',i+1)
    add(1.5,1.4,38,6,'D2',1)
    for i,(s,m,name) in enumerate([(6,38,'D2'),(5,45,'A2'),(4,50,'D3')]):
        add(4,.45,m,s,name,1)
        add(5+i*.25,.65,m,s,name,1)
    return (.55*np.tanh(5*x)).astype('float32'), sorted(ref,key=lambda r:r['time'])

if __name__=='__main__':
    from basic_pitch.inference import predict
    import torch
    torch.set_num_threads(2)
    audio,truth=make_probe()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'distorted-drop-d.wav';sf.write(path,audio,12000)
        _,_,events=predict(path)
    preds=dict(release=melody_notes(audio,12000),custom=predict_notes(load_detector(HERE/'acoustic-v1.pt'),audio,12000),
               basic=[dict(time=a,duration=b-a,midi=p) for a,b,p,*_ in events])
    results={}
    for engine,notes in preds.items():
        assigned,_=assign_phrase(notes,'drop-d')
        results[engine]=dict(metrics=metrics(truth,assigned,120,8),
            repeated_D_times=[round(n['time'],3) for n in assigned if n['midi']==38 and n['time']<1.25],
            sustained_D_events=[[round(n['time'],3),round(n['duration'],3)] for n in assigned if n['midi']==38 and 1.25<=n['time']<3.5])
    (HERE/'drop-d-results.json').write_text(json.dumps(results,indent=2)+'\n')
