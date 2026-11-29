"""Train a small frame model on players 00–02, using no dev/test annotations."""
import random
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from data import recordings,read
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend/models'))
from acoustic_frames import AcousticEncoder,features,LOW,PITCHES


def main():
    torch.set_num_threads(2)
    torch.manual_seed(79)
    rng=random.Random(79)
    samples=[]
    for key in recordings('train'):
        audio,notes,_=read(key,16)
        x=features(audio,12000).half()
        target=torch.zeros(len(x),PITCHES,2,dtype=torch.uint8)
        for n in notes:
            p=n['midi']-LOW
            if not 0<=p<PITCHES: continue
            a=round(n['time']*100)
            b=round((n['time']+n['duration'])*100)
            target[a:max(a+1,b),p,0]=1
            target[max(0,a-1):a+3,p,1]=1
        samples.append((x,target))
    model=AcousticEncoder()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for step in range(320):
        xs,ys=[],[]
        for _ in range(6):
            x,y=rng.choice(samples)
            i=rng.randrange(len(x)-96)
            xs.append(x[i:i+96]);ys.append(y[i:i+96])
        pred=model(torch.stack(xs).float())
        loss=F.binary_cross_entropy_with_logits(pred,torch.stack(ys).float(),pos_weight=torch.tensor([4.,10.]))
        opt.zero_grad();loss.backward();opt.step()
        if step%40==0:print(step,float(loss.detach()),flush=True)
    torch.save(dict(format="oliphonic-acoustic-v1",weights=model.state_dict(),thresholds=(.53,.5)),
               ROOT/'benchmarks/guitarset/acoustic-v1.pt')

if __name__=='__main__':main()
