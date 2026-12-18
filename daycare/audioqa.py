from pathlib import Path
import json,numpy as np,wave
w=Path(__file__).parent/'work'
with wave.open(str(w/'audio.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
rows=json.loads((w.parent/'poolset.json').read_text())
out=[]
for n,(s,i,*_) in enumerate(rows):
    y=x[(i-12)*160:(i+18)*160].astype(float)
    z=np.abs(np.fft.rfft(y.reshape(-1,320)*np.hanning(320)))**2
    e=z[:,6:36].sum(1)
    q=(np.sort(e)[-4:].mean()/(1e7+np.percentile(e,20)))**.4*(e.sum()/z.sum())**.5*(e.max()/1e10)**.16
    out.append((q,n,i))
print(' '.join(f'{n}={i/100}' for q,n,i in sorted(out)[:60]))
