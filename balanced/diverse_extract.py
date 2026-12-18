"""Seek by source time and sample 31 frames centered on a bark peak."""
from pathlib import Path
import cv2,numpy as np,json,time,sys,concurrent.futures as cf
w=Path(__file__).resolve().parent/'work/diverse'
files=json.loads((w/'sources.json').read_text(encoding='utf-8-sig'))
long={1:31322,2:27348,9:12647,10:18091}
old={i:[] for i in long}
for line in (w.parents[1]/'expanded/barks_1500.jsonl').read_text().splitlines():
    r=json.loads(line)
    old[2 if r['source']=='play' else 1].append(r['peak_cs'])
old={i:np.array(v) for i,v in old.items()}
cv2.setNumThreads(1)


def process(args):
    i,peaks=args
    folder=w/str(i)/'clips'
    folder.mkdir(exist_ok=True,parents=True)
    cap=cv2.VideoCapture(files[i],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
    assert cap.isOpened()
    fps=cap.get(5)
    for t in sorted(peaks):
        name=folder/f'{t}.avi'
        if name.exists(): continue
        start=t/100-.6
        cap.set(cv2.CAP_PROP_POS_MSEC,1000*max(start-.12,0))
        stamps=[]
        frames=[]
        for _ in range(int(fps*2.5)+10):
            if not cap.grab():break
            ts=cap.get(cv2.CAP_PROP_POS_MSEC)*.001
            if ts<start-.05:continue
            if ts>start+1.26:break
            ok,f=cap.retrieve()
            if ok:
                stamps.append(ts)
                frames.append(cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA))
        if not stamps or min(abs(np.array(stamps)-t/100))>.04:
            print('seek failed',i,t,stamps[:1],stamps[-1:],flush=True)
            continue
        idx=np.abs(np.array(stamps)[None,:]-(start+np.arange(31)*.04)[:,None]).argmin(1)
        tmp=folder.parent/f'tmp{t}.avi'
        out=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'MJPG'),25,(640,360))
        assert out.isOpened()
        for k in idx:out.write(frames[k])
        out.release()
        name.with_suffix('.json').write_text(json.dumps([round(stamps[k],5) for k in idx]))
        tmp.replace(name)
    cap.release()


def choose(i,rows,limit):
    used=set()
    out=[]
    for r in sorted(rows,key=lambda x:-x['score']):
        t=r['peak']
        if i in long:
            if (abs(old[i]-t)<100).any():continue
            bucket=int(t*limit/(long[i]*100))
            if bucket in used:continue
            used.add(bucket)
        out.append(t)
    return out


if __name__=='__main__':
    t0=time.time()
    if len(sys.argv)==2 and sys.argv[1]=='test':
        process((2,[200000,1234567,2531280]))
        print(time.time()-t0)
        sys.exit()
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 600
    done=set()
    with cf.ThreadPoolExecutor(5) as pool:
        while True:
            final=(w/'audio.flag').exists()
            tasks=[]
            for i in [0,4,5,6,7,8,3,9,10,1,2]:
                p=w/str(i)/'peaks.json'
                if not p.exists():continue
                targets=choose(i,json.loads(p.read_text()),limit)
                available=sorted(t for t in targets if (i,t) not in done and not (p.parent/'clips'/f'{t}.avi').exists())
                for j in range(0,len(available),6):
                    tasks.append((i,available[j:j+6]))
            if tasks:
                tasks=tasks[:20]
                list(pool.map(process,tasks))
                done.update((i,t) for i,ts in tasks for t in ts)
                print(round(time.time()-t0),len(done),tasks[-1][0],flush=True)
            elif final:break
            else:time.sleep(2)

