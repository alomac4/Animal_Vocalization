"""Peak candidates only. All boundaries are estimated in centiseconds."""
from pathlib import Path
import concurrent.futures as cf
import subprocess,json,sys,threading,time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from scripts.bark_peaks.model import predict,load_checkpoint
OUT=ROOT/'balanced/work/diverse'
LOCK=threading.Lock()


def gate(p,a,x,short):
    # Estimate level in the speech/bark band to reject wind and quiet passages.
    bins=x[:len(x)//160*160].reshape(-1,160)
    power=np.zeros(len(bins))
    for h in range(0,len(bins),2048):
        amp=np.fft.rfft(bins[h:h+2048],axis=1)
        power[h:h+len(amp)]=(np.abs(amp[:,3:56])**2).sum(1)*(2/160**2)
    db=10*np.log10(1e-11+np.convolve(power,[.08,.23,.38,.23,.08],'same'))
    peaks=np.where((p[1:-1]>=p[:-2])&(p[1:-1]>p[2:])&(p[1:-1]>(.34 if short else .44)))[0]+1
    out=[]
    for t in peaks.tolist():
        if t<54 or t+52>=len(db) or a[t]<(.60 if short else .76):continue
        level=float(db[t-2:t+3].max())
        if level<(-39 if short else -33): continue
        floor=float(np.percentile(db[max(t-110,0):t+111],20))
        snr=level-floor
        if snr<(5 if short else 8):continue
        if out:
            j=out[-1]['peak']
            if t-j<9 or (t-j<18 and min(level,db[j])-db[j:t+1].min()<3):
                if p[t]<=p[j]:continue
                out.pop()
        threshold=max(level-16,min(floor+4,level-6))
        lo,hi=t-2,t+3
        while lo>t-22 and db[lo]>=threshold and a[lo]>.31:lo-=1
        while hi<t+34 and db[hi]>=threshold and a[hi]>.31:hi+=1
        quiet=bool(a[lo-24:lo].max()<.28 and db[lo-24:lo].max()<min(level-12,-32))
        rank=p[t]*a[t]**.55*10**(min(0,level+12)/80)*min(1.0,snr/19)**.55
        out.append(dict(peak=t,start=lo,end=hi,quiet_before=quiet,score=round(float(rank),6),
                        peak_prob=round(float(p[t]),4),activity=round(float(a[t]),4),
                        db=round(level,2),snr=round(snr,2)))
    return out


def scan(idx):
    dst=OUT/str(idx)
    dst.mkdir(exist_ok=True)
    raw=dst/'audio.raw'
    proc=subprocess.Popen([str(ROOT/'backend/tools/ffmpeg/ffmpeg.exe'),'-nostdin','-v','error',
        '-i',sources[idx],'-map','0:a:0','-ac','1','-ar','16000','-af','aresample=async=1:first_pts=0',
        '-f','s16le','pipe:1'],stdout=subprocess.PIPE)
    candidates=[]
    block=30000
    pos=0
    with proc,raw.open('wb') as f:
        while True:
            buf=proc.stdout.read((block+(200 if pos==0 else 0))*320)
            if not buf:break
            f.write(buf)
            f.flush()
            offset=max(0,pos-200)
            x=np.memmap(raw,'<i2','r',offset=offset*320).astype(np.float32)/32768.
            with LOCK:
                p,a=predict(net,x,device='cuda',chunk_s=60)
            last=len(x)//160+offset<pos+block+200
            for row in gate(p,a,x,idx not in (1,2,9,10)):
                for k in ('start','peak','end'):row[k]+=offset
                if pos<=row['peak'] and (last or row['peak']<pos+block):candidates.append(row)
            tmp=dst/'peaks.tmp'
            tmp.write_text(json.dumps(candidates,separators=(',',':')))
            for _ in range(30):
                try:
                    tmp.replace(dst/'peaks.json')
                    break
                except PermissionError:time.sleep(.1)
            else:raise RuntimeError('peaks.json held open')
            pos+=block
            if pos%(block*10)==0:print(idx,pos//100,len(candidates),flush=True)
            if last:break
        assert proc.wait()==0
    print('done',idx,raw.stat().st_size/32000,len(candidates),flush=True)
    (dst/'audio_done.json').write_text(json.dumps(dict(count=len(candidates),samples=raw.stat().st_size//2)))


if __name__=='__main__':
    sources=json.loads((OUT/'sources.json').read_text(encoding='utf-8-sig'))
    torch.set_num_threads(1)
    net,_=load_checkpoint(ROOT.parent/'Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt',map_location='cuda')
    order=list(map(int,sys.argv[1:])) or [0,4,5,8,6,7,3,1,2,9,10]
    if (OUT/'audio.flag').exists():
        raise FileExistsError('Existing audio scan is marked complete')
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(scan,order))
    if sorted(order)==list(range(len(sources))):
        total=0
        for idx in order:
            dst=OUT/str(idx)
            records=json.loads((dst/'peaks.json').read_text())
            summary=json.loads((dst/'audio_done.json').read_text())
            assert summary['count']==len(records)
            assert summary['samples']==(dst/'audio.raw').stat().st_size//2
            assert all(0<r['start']<r['peak']<r['end']<summary['samples']/160 for r in records)
            assert all(u['peak']<v['peak'] for u,v in zip(records,records[1:]))
            total+=len(records)
        (OUT/'audio.flag').write_text(str(total))
