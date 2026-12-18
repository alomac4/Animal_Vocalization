from pathlib import Path
import numpy as np,json,cv2,concurrent.futures,time
p=Path(__file__).resolve().parent
w=p/'work';v=w/'expand'
rows=list(map(json.loads,(p/'barks_500.jsonl').read_text().splitlines()))+json.loads((v/'pool.json').read_text())+json.loads((v/'extra.json').read_text())
cv2.setNumThreads(1)
def metrics(j):
    e=rows[j];i=e['peak_cs']
    dst=v/f'feature{j}.npz'
    for _ in range(240):
        if dst.exists():break
        time.sleep(1)
    with np.load(dst) as f:motion=f['motion']; masks=np.unpackbits(f['masks'],axis=-1);pix=f['pixels']
    with np.load(v/f'crop{j}.npz') as f:
        bounds=f['bounds'];gray=f['gray'];fr=int(f['first']);assert i==f['peak']
    if j<500:peak=e['reel_first_frame']+round(i/4)-e['start_cs']//4-fr
    else:peak=round(i/4)-fr
    peak=max(2,min(9,peak))
    box=bounds[:,peak,:4]
    n=len(box)
    # Estimate scene density from independently detected boxes at the peak.
    if e.get('source')!='daycare':
        l,h,groups=json.loads((w/f'f{i}.json').read_text())
        group=groups[round(i/4)-l//4]
        density=max(2,sum(b[4]>=.5 and min(b[2]-b[0],b[3]-b[1])>=18 for b in group))
    else:density=None
    sizes=np.sqrt((box[:,2]-box[:,0])*(box[:,3]-box[:,1]))
    sharp=[]
    angles=[]
    for r in range(n):
        obj,head,mouth,jaw,neck=masks[r,peak]
        q=cv2.erode(obj,np.ones((5,5),'uint8')).astype(bool)
        sharp.append(round(float(cv2.Laplacian(gray[r,peak],cv2.CV_32F)[q].var()),1) if q.any() else 0)
        if head.sum()<35:ang='obscured'
        else:
            x=np.where(head)[1].mean()-np.where(obj)[1].mean()
            ang='left' if x<-14 else 'right' if x>14 else 'axial'
        angles.append(ang)
    proximity=None;sim=None;support=0
    if n==2:
        a,b=box
        gap=np.maximum(0,np.maximum(a[:2],b[:2])-np.minimum(a[2:],b[2:]))
        proximity=round(float(np.linalg.norm(gap)/np.mean(sizes)),3)
        # Mean direction cosine of head movement relative to the body.
        sl=slice(peak-2,peak+3)
        vel=motion[:,sl,1,:2]-motion[:,sl,0,:2]
        speed=np.linalg.norm(vel,axis=-1)
        ok=(motion[:,sl,1,3]>.008).all(0)&(speed.min(0)>.22)
        support=int(ok.sum())
        if support>=2:
            score=(vel[0]*vel[1]).sum(-1)/np.maximum(speed.prod(0),1e-5)
            sim=round(float(np.mean(score[ok])),4)
    return dict(distance=proximity,similarity=sim,support=support,density=density,view=angles,sharpness=sharp,size=sizes.round(1).tolist(),coverage=(masks.sum((3,4))>0).sum(1).tolist(),peak=peak)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    data=list(pool.map(metrics,range(len(rows))))
(v/'metrics.json').write_text(json.dumps(data))
for zone in [data[:500],data[500:]]:
    for dist in [.5,1,1.5]:
        print(dist,[sum(z['similarity'] is not None and z['distance']<=dist and z['similarity']>=sim for z in zone) for sim in [0,.2,.35,.5]])
    print('sharp',np.percentile([np.mean(x['sharpness']) for x in zone],[25,50,75]))
