from pathlib import Path
import sys,json,cv2,numpy as np,concurrent.futures
p=Path(__file__).resolve().parent
w=p/'work';v=w/'expand'
cv2.setNumThreads(1)
old=list(map(json.loads,(p/'parts/index_500.jsonl').read_text().splitlines()))
tiles=np.memmap(w/'tiles.bin','uint8','r',shape=(14963,252,252,3))
meta=json.loads((w/'tiles.json').read_text())
def cut(item):
    j,e=item
    dst=v/f'crop{j}.npz'
    if dst.exists():return
    tracks=[];bounds=[]
    if j<500:
        for a,b in e['feature_rows'].values():
            start=a+(b-a-12)//2
            tracks.append(tiles[start:start+12])
            bounds.append([z[4:] for z in meta[start:start+12]])
        fr=meta[start][2]
    else:
        t=e['peak_cs']
        c=cv2.VideoCapture(str(w/f'p{t}.avi'))
        ims=[c.read()[1] for _ in range(22)]
        c.release()
        mid=round(t/4)
        l=e['start_cs']//4-mid+12
        end=(e['end_cs']+3)//4-mid+12
        fr=mid-12+(l+end-12)//2
        start=fr-mid+12
        for k in ['caller','second']:
            boxes={l+n:q[:4] for n,q in enumerate(e[k])}
            for seq,step in [(range(l-1,start-1,-1),-1),(range(end,start+12),1)]:
                for n in seq:
                    a,b,h,f=boxes[n-step]
                    x,y=max(0,a-14),max(0,b-14)
                    mat=cv2.matchTemplate(ims[n][y:f+14,x:h+14],ims[n-step][b:f,a:h],cv2.TM_CCOEFF_NORMED)
                    _,score,_,(u,r)=cv2.minMaxLoc(mat)
                    boxes[n]=[x+u,y+r,x+u+h-a,y+r+f-b] if score>.55 else boxes[n-step]
            bs=[];tr=[]
            for n in range(start,start+12):
                a,b,h,f=boxes[n]
                s=round(1.24*max(h-a,f-b));x,y=(a+h-s)//2,(b+f-s)//2
                tr.append(cv2.warpAffine(ims[n],np.float32([[1,0,-x],[0,1,-y]])*252/s,(252,252)))
                bs.append([a,b,h,f,x,y,s])
            tracks.append(np.array(tr));bounds.append(bs)
    color=np.asarray(tracks)
    gray=np.array([[cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(128,128),interpolation=cv2.INTER_AREA) for img in tr] for tr in color])
    np.savez(dst,gray=gray,bounds=np.array(bounds),first=fr,anchors=color[:,[2,6,10]],peak=e['peak_cs'])
records=old+json.loads((v/'pool.json').read_text())
if '--extra' in sys.argv:records+=json.loads((v/'extra.json').read_text())
with concurrent.futures.ThreadPoolExecutor(5) as ex:
    for j,_ in enumerate(ex.map(cut,enumerate(records))):
        if j%200==0:print(j,flush=True)
