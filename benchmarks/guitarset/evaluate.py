"""Evaluate the tab assigned by the common mapper; keep source and mixture scores distinct."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from data import recordings, read, bass_drums
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'backend'),str(ROOT/'backend/models')]
from phrase_fingering import assign_phrase
from song_score import render
from pitch_tracking import melody_notes


def metrics(ref, pred, bpm, length):
    """Maximize number of exact-pitch onset matches within 50 ms, then minimize timing error."""
    matched=[]
    for pitch in sorted({n['midi'] for n in ref}):
        a=[i for i,n in enumerate(ref) if n['midi']==pitch]
        b=[i for i,n in enumerate(pred) if n['midi']==pitch]
        if not b:continue
        dist=np.abs(np.subtract.outer([ref[i]['time'] for i in a],[pred[i]['time'] for i in b]))
        rows,cols=linear_sum_assignment(np.where(dist<=.050001,dist,1e4))
        matched.extend((a[r],b[c]) for r,c in zip(rows,cols) if dist[r,c]<=.050001)
    missing=set(range(len(ref)))-{a for a,_ in matched}
    extra=set(range(len(pred)))-{b for _,b in matched}
    corrections=np.zeros(max(1,math.ceil(length*bpm/240)), dtype=int)
    def add(t):
        corrections[min(len(corrections)-1,int(t*bpm/240))]+=1
    def cell(t):
        return math.floor(t*bpm/15+.5)
    for i in missing:add(ref[i]['time'])
    for i in extra:add(pred[i]['time'])
    offset_errors=grid_errors=0
    onset_ms=0.
    for a,b in matched:
        r,p=ref[a],pred[b]
        rend=r['time']+r['duration'];pend=p['time']+p['duration']
        inaccurate=abs(rend-pend)>max(.05,r['duration']*.2)
        grid=cell(r['time'])!=cell(p['time'])
        onset_ms+=1000*abs(r['time']-p['time'])
        offset_errors+=int(inaccurate);grid_errors+=int(grid)
        if inaccurate or grid:add(r['time'])
    return dict(reference=len(ref),matched=len(matched),missed=len(missing),extra=len(extra),
                wrong_offset=offset_errors,wrong_grid=grid_errors,onset_abs_ms=round(onset_ms,2),
                bars=len(corrections),edits=int(corrections.sum()),edits_by_bar=corrections.tolist())


def score_text(notes,warnings,bpm,length,key,tuning='standard'):
    return render(dict(title=key,notes=notes,warnings=warnings,part="Guitar",tuning=tuning,capo=0,
                       beats=4,bpm=bpm,duration=length))


def run(engine):
    import torch
    torch.set_num_threads(2)
    if engine=='custom':
        from acoustic_frames import load_detector,predict_notes
        model=load_detector(HERE/'acoustic-v1.pt')
    if engine=='basic':
        import basic_pitch
        from basic_pitch.inference import Model,predict
        import onnxruntime as ort
        model=Model.__new__(Model)
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        model.model_type=Model.MODEL_TYPES.ONNX
        model.model=ort.InferenceSession(str(basic_pitch.ICASSP_2022_MODEL_PATH),opts,providers=['CPUExecutionProvider'])
    records=[]
    for split in ('dev','test'):
        for i,key in enumerate(recordings(split)):
            original,ref,bpm=read(key)
            for condition in (['isolated','mix'] if i in (0,3) else ['isolated']):
                audio=original if condition=='isolated' else bass_drums(original,bpm)
                if engine=='release':
                    notes=melody_notes(audio,12000)
                elif engine=='custom':
                    notes=predict_notes(model,audio,12000)
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        path=Path(tmp)/'clip.wav';sf.write(path,audio,12000,subtype='FLOAT')
                        _,_,events=predict(path,model)
                    notes=[dict(time=float(a),duration=float(b-a),midi=int(p)) for a,b,p,*_ in events]
                pos,warnings=assign_phrase(notes)
                seconds=len(audio)/12000
                record=dict(engine=engine,split=split,take=key,condition=condition,
                            bpm=bpm,seconds=seconds,**metrics(ref,pos,bpm,seconds))
                records.append(record)
                if condition=='isolated' and split=='test' and i==1:
                    kit=HERE/'playtest';kit.mkdir(exist_ok=True)
                    sf.write(kit/'riff.flac',audio,12000)
                    (kit/(engine+'.txt')).write_text(score_text(pos,warnings,bpm,seconds,key))
                    (kit/'reference.txt').write_text(score_text(ref,[],bpm,seconds,key))
                print(engine,split,key,condition,record['matched'],flush=True)
    (HERE/(engine+'-results.json')).write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',choices=['basic','release','custom'])
    run(parser.parse_args().engine)
