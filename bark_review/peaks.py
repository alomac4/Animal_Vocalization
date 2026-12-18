"""Offline proposals only. Run in the isolated audio environment from the repository root."""
import sys, wave
from pathlib import Path
import numpy as np
import torch
from scipy.signal import find_peaks

sys.path.append(str(Path.cwd()))
from scripts.bark_peaks.model import load_checkpoint, predict

torch.set_num_threads(6)
model, _ = load_checkpoint('../Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt')
cache = Path(__file__).parent / 'cache'
with wave.open(str(cache / 'audio.wav')) as f:
    assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
    x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype('f')
x /= 32768
p, a = predict(model, x)
idx = find_peaks(p, height=.5, distance=6)[0]
np.savez(cache / 'scores.npz', peak=p, activity=a, idx=idx)
print(len(idx), np.percentile(p[idx], [10,50,90]), idx[:15])
