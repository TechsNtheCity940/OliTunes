import importlib.util
from pathlib import Path
import sys
import unittest

import torch
from acoustic_frames import AcousticEncoder,features,load_detector,predict_notes

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("oli_experiment",HERE/"O.L.I.Phonic_model.py")
legacy=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=legacy
spec.loader.exec_module(legacy)


class WiringTests(unittest.TestCase):
    def test_prefix_depends_on_audio_and_encoder_has_gradients(self):
        torch.manual_seed(12)
        model=legacy.OliPhonic(d_model=32,depth_enc=1,depth_dec=1,n_heads=4).eval()
        x=torch.randn(1,12000)
        prefix=torch.tensor([[1,3,20,2]])
        real=model(x,prefix)
        self.assertGreater((real['logits']-model(torch.zeros_like(x),prefix)['logits']).abs().max().item(),1e-5)
        real['loss_token'].backward()
        self.assertGreater(model.encoder.proj.weight.grad.abs().sum().item(),0.)

    def test_repeated_picks_and_rest(self):
        import numpy as np
        pick=legacy.gen_sine(220,.18)
        rest=np.zeros(4410)
        wav=np.concatenate([pick,rest,pick,rest,legacy.gen_sine(220,1)])
        segments=legacy.analyze_segments(wav,44100)
        self.assertEqual(len(segments),3)
        for (start,_,duration),(expected,length) in zip(segments,[(0,.18),(.28,.18),(.56,1.)]):
            self.assertAlmostEqual(start,expected,delta=.02)
            self.assertAlmostEqual(duration,length,delta=.02)

    def test_checkpoint_separates_signal_and_silence(self):
        checkpoint=HERE.parents[1]/'benchmarks/guitarset/acoustic-v1.pt'
        net=load_detector(checkpoint)
        import numpy as np
        x=.25*np.sin(2*np.pi*220*np.arange(12000)/12000)
        self.assertEqual(predict_notes(net,x*0,12000),[])
        self.assertTrue(any(n['midi']==57 for n in predict_notes(net,x,12000)))

if __name__=='__main__':unittest.main()
