"""Pitch-conditioned acoustic encoder with supervised onset and sustain outputs."""
import math

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

RATE, HOP, LOW, HIGH = 12000, 120, 38, 88
PITCHES = HIGH - LOW + 1


def features(audio, rate):
    if rate != RATE:
        g = math.gcd(RATE, rate)
        audio = resample_poly(audio, RATE//g, rate//g)
    signal = torch.as_tensor(audio, dtype=torch.float32)
    result = []
    pitches = torch.arange(LOW, HIGH+1, dtype=torch.float32)
    # Include subharmonics so the network can distinguish a fundamental from a partial.
    harmonics = torch.tensor([0.5, 1, 2, 3, 4, 5, 6])
    hz = (440 * 2**((pitches-69)/12))[:, None] * harmonics
    for size in (512, 1024, 2048):
        spec = torch.stft(signal, size, HOP, window=torch.hann_window(size),
                          return_complex=True, pad_mode="constant").abs().T
        bins = (hz*size/RATE).clamp(0, size//2-1)
        a = bins.long()
        value = spec[:,a]*(1-(bins-a)) + spec[:,a+1]*(bins-a)
        result.append(torch.log1p(value*8/size*100))
    return torch.cat(result, dim=-1)


class AcousticEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(21,24,(5,3),padding=(2,1)),nn.SiLU(),
                                   nn.Conv2d(24,24,(5,5),padding=(2,2)),nn.SiLU())
        self.context = nn.TransformerEncoderLayer(24,4,64,dropout=.05,batch_first=True)
        self.output = nn.Conv2d(24,2,1)

    def forward(self, x):
        h = self.local(x.permute(0,3,1,2))
        # Cross-pitch pooled context lets the network condition each local decision on the phrase.
        context = self.context(h.amax(dim=3).transpose(1,2)).transpose(1,2)
        return self.output(h+context.unsqueeze(-1)).permute(0,2,3,1)


def load_detector(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != "oliphonic-acoustic-v1":
        raise ValueError("Incompatible acoustic checkpoint.")
    model = AcousticEncoder()
    model.load_state_dict(data["weights"])
    model.thresholds = data["thresholds"]
    return model.eval()


@torch.inference_mode()
def predict_notes(model, audio, rate):
    # Limit STFT workspaces as well as attention. Carry output activations across chunks.
    size = rate * 20
    probabilities = []
    for start in range(0,len(audio),size):
        left, right = max(0,start-rate), min(len(audio),start+size+rate)
        x = features(audio[left:right], rate)
        chunks = []
        for i in range(0,len(x),96):
            pre = max(0,i-16)
            logits = model(x[None,pre:i+112])
            chunks.append(logits[0,i-pre:i-pre+min(96,len(x)-i)].sigmoid().numpy())
        take = math.ceil(min(size,len(audio)-start)*100/rate)
        offset = round((start-left)*100/rate)
        probabilities.append(np.concatenate(chunks)[offset:offset+take])
    if not probabilities:
        return []
    prob = np.concatenate(probabilities)
    frame_threshold, onset_threshold = getattr(model,"thresholds",(.5,.5))
    notes = []
    for col in range(PITCHES):
        frames, attack = prob[:,col].T
        start = None
        for i, active in enumerate(np.r_[frames>=frame_threshold,False]):
            peak = i>0 and i+1<len(attack) and attack[i]>=onset_threshold and attack[i-1]<attack[i]>=attack[i+1]
            if start is not None and (not active or (peak and i-start>=7)):
                if i-start>=5:
                    notes.append(dict(time=start/100,duration=(i-start)/100,midi=col+LOW))
                start=None
            if active and start is None:
                start=i
    return sorted(notes,key=lambda n:(n["time"],n["midi"]))
