from pathlib import Path
import sys,torch,numpy as np,wave,json
from scipy.signal import find_peaks,sosfilt,butter
from scipy.ndimage import gaussian_filter1d
p=Path(__file__).resolve().parent
src=p/'work/test960'
w=p/'work/dense'
w.mkdir(exist_ok=True)
sys.path.append(str(p.parent))
from scripts.bark_peaks.model import load_checkpoint,predict
torch.set_num_threads(4)
with wave.open(str(src/'sound.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
if (w/'prob.npz').exists():
    with np.load(w/'prob.npz') as f:a,b=f['a'],f['b']
else:
    net,_=load_checkpoint(p.parent.parent/'Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt')
    a,b=predict(net,x)
    np.savez(w/'prob.npz',a=a,b=b)
def gate(x,a,b):
    y=sosfilt(butter(4,[300,5500],fs=16000,btype='band',output='sos'),x)
    power=(y[:len(x)//160*160].reshape(-1,160)**2).mean(1)
    db=10*np.log10(1e-10+gaussian_filter1d(power,1.15))
    frames=10*np.log10(1e-10+power[:len(power)//4*4].reshape(-1,4).mean(1))
    review=[]
    for i in find_peaks(a,height=.4,prominence=.08)[0]:
        if i<35 or i>=len(db)-40:continue
        floor=np.percentile(db[max(0,i-100):i+101],25)
        reason=''
        if db[i]<-26:reason='low level'
        elif db[i]-floor<12:reason='low contrast'
        elif b[i]<.85:reason='low activity'
        elif frames[round(i/4)]<-30:reason='quiet frame'
        review.append(dict(t=int(i),db=float(db[i]),snr=float(db[i]-floor),peak=float(a[i]),active=float(b[i]),reason=reason))
    kept=[]
    for e in sorted(review,key=lambda z:-z['peak']):
        if e['reason']:continue
        i=e['t']
        for k in kept:
            lo,hi=sorted((i,k))
            if hi-lo<8 or (hi-lo<18 and min(db[i],db[k])-db[lo:hi+1].min()<3):
                e['reason']='same pulse'
                break
        else:kept.append(i)
    for j,i in enumerate(sorted(kept)):
        e=next(z for z in review if z['t']==i)
        n=round(i/4)
        e['frames']=[n]
        for step in (-1,1):
            for h in range(1,7):
                m=n+step*h
                if frames[m]<max(-30,db[i]-18) or b[m*4:m*4+4].max()<.48:break
                if any(abs(m*4-k)<abs(m*4-i) for k in kept):break
                e['frames'].append(m)
        e['frames'].sort()
    return review,frames
review,frames=gate(x,a,b)
for quiet in (np.zeros_like(x),x*.001):
    assert not any(not z['reason'] for z in gate(quiet,a,b)[0])
old={z[0] for z in json.loads((src/'peaks.json').read_text())}
new={e['t'] for e in review if not e['reason']}
print(len(old),len(new),len(old-new),sorted(new-old))
print('pairs <200ms',[(i,j) for i,j in zip(sorted(new),sorted(new)[1:]) if j-i<20])
(w/'gate.json').write_text(json.dumps(review))
np.save(w/'level.npy',frames)
(w/'peaks.json').write_text(json.dumps([[i,float(a[i])] for i in sorted(new-old)]))
