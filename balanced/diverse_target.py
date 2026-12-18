"""Top up with two-model bark evidence and separated timestamps."""
from pathlib import Path
import sys,json,time,concurrent.futures as cf
sys.path.append(str(Path(__file__).resolve().parent))
from diverse_extract import w,process,old

def select(i):
    f=w/str(i)
    p=json.loads((f/'panns.json').read_text())
    peaks=json.loads((f/'peaks.json').read_text())
    have={int(path.stem) for path in (f/'clips').glob('*.avi')}
    out=[]
    for e in sorted(peaks,key=lambda e:-e['score']*p[str(e['peak'])][0]):
        t=e['peak']
        bark,dog,speech=p[str(t)]
        if bark<.085 or e['score']<.26 or speech>.78 or e['db']< -30 or e['activity']<.80:continue
        if any(t+j in have for j in range(-29,30)) or (abs(old[i]-t)<60).any():continue
        have.add(t)
        out.append(t)
    return sorted(out[:1250])

if __name__=='__main__':
    manifest=w/'targets.json'
    if manifest.exists():plans={int(k):v for k,v in json.loads(manifest.read_text()).items()}
    else:
        plans={i:select(i) for i in (1,2,9,10)}
        manifest.write_text(json.dumps(plans))
    print({i:len(v) for i,v in plans.items()},flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        for j in range(0,max(map(len,plans.values())),60):
            jobs=[(i,v[k:k+10]) for i,v in plans.items() for k in range(j,min(j+60,len(v)),10)]
            list(pool.map(process,jobs))
            print(j,flush=True)
    (w/'extracted.flag').touch()
    for _ in range(1800):
        if all((p.parents[1]/'tracks'/(p.stem+'.json')).exists() for p in w.glob('*/clips/*.avi')):
            (w/'tracked.flag').touch()
            break
        time.sleep(4)
