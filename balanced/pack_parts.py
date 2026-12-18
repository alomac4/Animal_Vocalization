from pathlib import Path
from collections import defaultdict
import cv2,json,wave,sys,numpy as np
p=Path(__file__).resolve().parent
w=p/'work'
dst=p/'parts'
testing='--test960' in sys.argv
if testing:w=dst=w/'test960'
if '--dense' in sys.argv:
    testing=True
    w=dst=p/'work/dense'
cv2.setNumThreads(1)
rows=json.loads((w/'tiles.json').read_text())
events={e['id']:e for e in map(json.loads,(p/'barks_500.jsonl').read_text().splitlines())}
if testing:events={e['id']:e for e in json.loads((w/'events.json').read_text())}
sil=np.load(w/'sil.npy','r')
flow=np.load(w/'flow.npy','r')
points=np.load(w/'points.npy')/2
if testing and (w/'points920.npy').exists():
    for a in (920,1840,2760):
        points[a:a+920]=np.load(w/f'points{a}.npy','r')[a:a+920]/2
if '--shards' in sys.argv:
    for a,b in [(7000,9700),(9700,12400),(12400,len(rows))]:
        points[a:b]=np.load(w/f'points{a}.npy','r')[a:b]/2
groups=defaultdict(list)
for i,row in enumerate(rows):groups[tuple(row[:2])].append(i)
semantic={}
for f in w.glob('anat*.npz'):
    with np.load(f) as z:semantic.update(zip(z['ids'],z['m']))
for f in w.glob('small*.npz'):
    with np.load(f) as z:semantic.update(zip(z['ids'],z['m']))
assert all(i in semantic for g in groups.values() for i in g[1::4]) or '--sample' in sys.argv
with wave.open(str((p/'work/test960' if '--dense' in sys.argv else w)/'sound.wav')) as f:
    assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
    audio=np.frombuffer(f.readframes(f.getnframes()//640*640),'<i2').reshape(-1,640).astype('f')/32768
rms=np.sqrt((audio**2).mean(1))
Y,X=np.mgrid[:126,:126]
grid=np.dstack([X,Y]).astype('f')
def main_component(m):
    n,label,stats,centroids=cv2.connectedComponentsWithStats(m.astype('uint8'))
    if n<2:return np.zeros_like(m,bool)
    scores=stats[1:,4]/(1+((centroids[1:]-63)**2).sum(1)/800)
    return label==1+np.argmax(scores)
def extract(i,g):
    eid,role,n,phase,a,b,c,d,x,y,s=rows[i]
    body=events[eid]['region']=='body'
    bounds=(X>=(a-x)*126/s-4)&(X<(c-x)*126/s+4)&(Y>=(b-y)*126/s-4)&(Y<(d-y)*126/s+4)
    dog=main_component(sil[i]&bounds)
    if dog.sum()<.13*bounds.sum() or dog.sum()>.94*bounds.sum():dog[:]=False
    k=min((k for k in g if k in semantic),key=lambda k:abs(k-i),default=None)
    parts=np.zeros((6,126,126),bool)
    if k is None or abs(k-i)>3:
        parts[0]=dog
        return parts,99
    raw=semantic[k].transpose(1,2,0)
    step=1 if k<i else -1
    for z in range(k+step,i+step,step):
        raw=cv2.remap(raw,grid+flow[z,int(step<0)].astype('f')/64, None,cv2.INTER_NEAREST)
    head,tail,legs,_,mouth=(raw.transpose(2,0,1)>np.array([116,115,110,255,112])[:,None,None])
    if not body:
        head=main_component(head&bounds)
        if head.sum()>.10*bounds.sum():dog=head.copy()
    if not dog.any():return parts,k-i
    parts[0]=dog
    head=main_component(head&dog)
    if head.sum()<max(65,.035*dog.sum()) or (body and head.sum()>.68*dog.sum()):return parts,k-i
    parts[1]=head
    muzzle=main_component(mouth&head)
    if 12<muzzle.sum()<head.sum()*.65:parts[2]=muzzle
    if not body:return parts,k-i
    hx=X[head].mean()
    dx=X[dog].mean()
    tail=main_component(tail&dog&~head)
    if 22<tail.sum()<dog.sum()*.26 and abs(X[tail].mean()-hx)>28 and (X[tail].mean()-dx)*(hx-dx)<0:
        parts[5]=tail
    # Restrict rear estimates to side views. Exclude front legs even when
    # the semantic model returns a single mask for all paws.
    side=np.sign(dx-hx)
    if abs(dx-hx)<17 or np.ptp(X[dog])<65:return parts,k-i
    if not parts[5].any() and abs(dx-hx)<24:return parts,k-i
    u=(X-dx)*side
    extent=np.percentile(u[dog&~parts[5]],98)
    legs=legs&dog&~head&~parts[5]&(u>3)&(Y>np.median(Y[dog])-4)
    if 40<legs.sum()<dog.sum()*.30 and np.ptp(Y[legs])>=10:
        parts[4]=legs
    torso=dog&~(head|parts[5]|legs)&(u>-.48*abs(dx-hx))&(u<extent*.74)
    top=np.argmax(torso,axis=0)
    good=torso.sum(0)>12
    if good.sum()>=16:
        band=torso&good[None,:]&(Y<top[None,:]+np.clip(torso.sum(0)*.25,4,11))
        if np.ptp(top[good])<24:parts[3]=band
    return parts,k-i
def face(i,m):
    q=points[i]
    if not np.isfinite(q).all() or not m[1].any():return None
    x,y=np.rint(q).astype(int).clip(0,125).T
    if m[1,y,x].mean()<.82 or np.ptp(q,axis=0).min()<8:return None
    if np.ptp(q,axis=0).prod()<.17*m[1].sum():return None
    return q
def residual(prev,cur):
    a=prev-prev[:35].mean(0)
    b=cur-cur[:35].mean(0)
    scale=np.linalg.norm(np.ptp(cur,axis=0))
    U,S,V=np.linalg.svd(a[:35].T@b[:35])
    if np.linalg.det(U@V)<0:return np.nan
    ratio=S.sum()/(a[:35]**2).sum()
    diff=np.linalg.norm(a@U@V*ratio-b,axis=1)/scale
    if not .76<ratio<1.32 or diff[:35].mean()>.062:return np.nan
    return np.sqrt(np.mean(diff[35:]**2))
N=len(rows)
masks=np.zeros((N,6,126,16),'uint8')
shift=np.full(N,99,'int8')
motion=np.full((N,6,3),np.nan,'f')
lm=np.full((N,46,2),np.nan,'f')
lower=np.full(N,np.nan,'f')
counts=np.zeros((N,6),int)
for group,g in groups.items():
    if '--sample' in sys.argv and g[0]>3000:break
    prev=None
    for i in g:
        m,shift[i]=extract(i,g)
        masks[i]=np.packbits(m,axis=-1)
        counts[i]=m.sum((1,2))
        x,y,s=rows[i][-3:]
        cur=face(i,m)
        if cur is not None:
            lm[i]=cur*s/126+[x,y]
            if prev is not None:lower[i]=residual(prev,cur)
        prev=cur
        if i==g[0] or not m[0].any() or not counts[i-1,0]:continue
        px,py,ps=rows[i-1][-3:]
        back=flow[i,0].astype('f')/64
        old=grid+back
        err=back+cv2.remap(flow[i-1,1].astype('f')/64,old,None,cv2.INTER_LINEAR)
        prior=np.unpackbits(masks[i-1,0],axis=-1)[:,:126]
        good=((err**2).sum(2)<4)&(cv2.remap(prior,old,None,cv2.INTER_NEAREST)>0)
        delta=(grid*s-old*ps)/126+np.float32([x-px,y-py])
        if (m[0]&good).sum()<50:continue
        center=np.median(delta[m[0]&good],0)
        for j,mask in enumerate(m):
            v=delta[mask&good]
            if len(v)>=max(10,.28*counts[i,j]):
                motion[i,j]=[*np.median(v,0),np.linalg.norm(v-center,axis=1).mean()]
    if g[0]//2000!=g[-1]//2000:print(g[0],flush=True)
print('coverage', (counts>0).sum(0),np.isfinite(lm[:,0,0]).sum(),np.isfinite(lower).sum())
if '--sample' in sys.argv:
    np.save(w/'sample.npy',masks[:3000])
    sys.exit()
ids,roles,frames,phase,*_=zip(*rows)
assert testing or (len(groups)==888 and len(events)==500)
np.savez_compressed(dst/'features.npz',event=ids,role=roles,frame=frames,phase=phase,
    box=np.array([r[4:8] for r in rows]),crop=np.array([r[-3:] for r in rows]),masks=masks,
    anchor_offset=shift,motion=motion,landmarks=lm,lower_face_residual=lower,audio_rms=rms[list(frames)])
if testing:sys.exit()
for size in (250,500):
    with (dst/f'index_{size}.jsonl').open('w') as f:
        for eid,e in list(events.items())[:size]:
            spans={}
            for role in 'AB':
                g=groups.get((eid,role))
                if not g:continue
                assert [rows[i][2] for i in g if rows[i][3]==0]==list(range(e['reel_first_frame'],e['reel_end_frame']))
                spans[role]=[g[0],g[-1]+1]
            f.write(json.dumps(dict(e,feature_rows=spans))+'\n')
    z=np.array([(counts[g][np.array(phase)[g]==0]>0).any(0) for (eid,role),g in groups.items() if int(eid[1:])<=size and role=='A'])
    print(size,'A any during',z.sum(0))
