"""Additional distributed samples with a per-recording budget."""
import sys,json,time
from pathlib import Path
import concurrent.futures as cf
sys.path.append(str(Path(__file__).resolve().parent))
from diverse_extract import choose,process,w,long,old,np

def additional(i,budget):
    peaks=json.loads((w/str(i)/'peaks.json').read_text())
    done=set(choose(i,peaks,510))
    done.update(int(p.stem) for p in (w/str(i)/'clips').glob('*.avi'))
    bins={}
    for e in sorted(peaks,key=lambda e:-e['score']):
        t=e['peak']
        if e['score']<.32 or e['activity']<.8 or e['snr']<9 or e['db']< -30:continue
        if t in done or (abs(old[i]-t)<100).any():continue
        if any(t+h in done for h in range(-48,49)):continue
        bins.setdefault(t//6000,[]).append(t)
        done.add(t)
    return sorted(t for _,t in sorted((rank,t) for items in bins.values() for rank,t in enumerate(items))[:budget])

if __name__=='__main__':
    start=time.time()
    desired={i:additional(i,b) for i,b in [(9,1150),(1,840),(10,430),(2,690)]}
    (w/'more.json').write_text(json.dumps(desired))
    print({i:len(v) for i,v in desired.items()},flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        for q in range(0,max(map(len,desired.values())),60):
            tasks=[(i,v[j:j+10]) for i,v in desired.items() for j in range(q,min(len(v),q+60),10)]
            list(pool.map(process,tasks))
            print(q,round(time.time()-start),flush=True)
    (w/'more.flag').touch()

