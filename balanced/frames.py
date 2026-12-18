from pathlib import Path
import json,numpy as np,sys,time
w=Path(__file__).resolve().parent/'work'
sys.path.insert(0,str(w.parent))
from boxes import get,detect
audio=np.memmap(w/'play.raw','<i2','r')
def interval(i):
    x=audio[(i-40)*160:(i+41)*160]
    hz=np.fft.rfftfreq(len(x),1/16000)
    x=np.fft.irfft(np.fft.rfft(x)*((hz>270)&(hz<4100)))
    e=np.convolve(np.sqrt((x.reshape(81,160)**2).mean(1)),[.25,.5,.25],'same')
    k=35+e[35:47].argmax()
    noise=np.percentile(e,15)
    threshold=noise+.17*(e[k]-noise)
    def edge(step):
        for j in range(k+3*step,k+(20 if step<0 else 26)*step,step):
            if max(e[j],e[j+step])<=threshold:return int(j)
        return int(k+step*(12 if step<0 else 17))
    return i+min(38,edge(-1))-40,i+max(44,edge(1))-39
ii=json.loads((w/'rank.json').read_text())[:int(sys.argv[1])]
pending=[i for i in ii if not (w/f'f{i}.json').exists()]
while pending:
    available=[i for i in pending if (w/f'q{i}.json').exists() and (w/f'q{i}.json').stat().st_size]
    if not available:time.sleep(3);continue
    for i in available:
        tracks=json.loads((w/f'q{i}.json').read_text())
        pending.remove(i)
        if not tracks:continue
        l,h=interval(i)
        ns=list(range(l//4-round(i/4)+12,(h+3)//4-round(i/4)+12))
        old=dict(zip([8,11,13,16],json.loads((w/f'b{i}.json').read_text())))
        missing=[n for n in ns if n not in old]
        if missing:
            frames=get(i,missing)
            for z in range(0,len(missing),4):old.update(zip(missing[z:z+4],detect(frames[z:z+4])))
        (w/f'f{i}.json').write_text(json.dumps([l,h,[old[n] for n in ns]]))
    print(len(pending),flush=True)
