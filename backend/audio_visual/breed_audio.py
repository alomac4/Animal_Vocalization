"""Frozen five-breed DogSpeak CNN; features are exploratory, not dog identities."""
import hashlib
from pathlib import Path

BREEDS = ['chihuahua', 'german shepherd', 'husky', 'pitbull', 'shiba inu']


def network():
    from torch import nn
    return nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d((4,1)),
        nn.Flatten(),nn.Dropout(.3),nn.Linear(256,5))


class BreedAudio:
    def __init__(self, checkpoint, expected_sha256):
        import numpy as np
        import torch
        path = Path(checkpoint)
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size < 4*1024*1024:
            raise ValueError('Expected bounded local breed checkpoint')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('Audio breed checkpoint integrity failure')
        weights = torch.load(path, map_location='cpu', weights_only=True)
        if weights.get('breeds') != BREEDS:
            raise ValueError('Unsupported audio breed vocabulary')
        self.model = network().eval()
        self.model.load_state_dict(weights['state_dict'], strict=True)
        if any(not torch.isfinite(x).all() for x in self.model.state_dict().values()):
            raise ValueError('Nonfinite breed checkpoint')
        mel = lambda f: 2595*np.log10(1+f/700)
        points = 700*(10**(np.linspace(mel(50),mel(7600),66)/2595)-1)
        frequency = np.linspace(0,8000,257)
        bank = np.stack([np.maximum(0,np.minimum((frequency-a)/(b-a),(c-frequency)/(c-b)))
                         for a,b,c in zip(points[:-2],points[1:-1],points[2:])])
        self.bank = torch.tensor(bank,dtype=torch.float32)
        self.window = torch.hann_window(512)

    def encode(self, mono, rate):
        import numpy as np
        import torch
        from scipy.signal import resample_poly
        from math import gcd
        if type(rate) is not int or not 8000 <= rate <= 192000:
            raise ValueError('Unsupported signature sample rate')
        x = np.asarray(mono,dtype=np.float32)
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError('Invalid signature waveform')
        g = gcd(rate,16000)
        if rate != 16000:
            x = resample_poly(x,16000//g,rate//g).astype(np.float32)
        start = max(0,(len(x)-32000)//2)
        view = np.zeros(32000,dtype=np.float32)
        part = x[start:start+32000];view[:len(part)] = part
        with torch.inference_mode():
            spec = torch.stft(torch.from_numpy(view[None]),512,hop_length=160,
                              window=self.window,return_complex=True).abs().square()
            feature = (self.bank@spec).clamp_min(1e-8).log()
            feature = (feature-feature.mean((1,2),keepdim=True))/feature.std((1,2),keepdim=True).clamp_min(1e-5)
            embedding = self.model[:13](feature[:,None])
            logits = self.model[14](embedding)
            weights = logits.double().softmax(1)[0].numpy()
            vector = embedding[0].numpy().copy()
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all() or norm <= 0:
            raise ValueError('Invalid signature embedding')
        return vector/norm, dict(zip(BREEDS,map(float,weights)))
