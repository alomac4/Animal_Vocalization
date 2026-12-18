from pathlib import Path
import numpy as np,json,cv2
root=Path(__file__).resolve().parent
w=root/'work'
dest=root/'gpu960'
dest.mkdir(exist_ok=True)
rows=list(map(json.loads,(root/'parts/index_500.jsonl').read_text().splitlines()))
with np.load(root/'parts/features.npz') as f:d=dict(f)
N=len(rows)
assert N==500 and rows[:250]==list(map(json.loads,(root/'parts/index_250.jsonl').read_text().splitlines()))
tiles=np.memmap(w/'tiles.bin','uint8','r',shape=(len(d['frame']),252,252,3))
cv2.setNumThreads(1)
im=np.zeros((N,2,12,252,252),'uint8')
parts=np.zeros((N,2,12,6,60,60),'uint8')
movement=np.zeros((N,2,12,32),'f')
audio=np.zeros((N,12),'f')
valid=np.zeros((N,2),bool)
frames=np.zeros((N,12),int)
for i,e in enumerate(rows):
    for j,(role,(a,b)) in enumerate(e['feature_rows'].items()):
        assert role=='AB'[j] and b-a>=12
        start=a+(b-a-12)//2
        ix=np.arange(start,start+12)
        if j:assert np.array_equal(frames[i],d['frame'][ix])
        frames[i]=d['frame'][ix]
        audio[i]=20*np.log10(1e-5+d['audio_rms'][ix])
        valid[i,j]=True
        for k,n in enumerate(ix):
            im[i,j,k]=cv2.cvtColor(tiles[n],cv2.COLOR_BGR2GRAY)
            for l,m in enumerate(np.unpackbits(d['masks'][n],axis=-1,count=126)):
                parts[i,j,k,l]=cv2.resize(m*255,(60,60),interpolation=cv2.INTER_AREA)
        motion=d['motion'][ix]*126/d['crop'][ix,2,None,None]
        lower=d['lower_face_residual'][ix,None]
        feat=np.column_stack([np.nan_to_num(motion.reshape(12,18)/5).clip(-3,3),np.isfinite(motion[:,:,0]),np.nan_to_num(lower*20).clip(0,3),np.isfinite(lower),parts[i,j].mean((-2,-1))/255])
        movement[i,j]=feat
# Hold out contiguous groups, keeping all 12 visually proposed two-dog examples
# for an exploratory agreement check. Never train on the proposal identities.
groups=[]
for i in sorted(range(N),key=lambda i:(rows[i]['source'],rows[i]['peak_cs'])):
    e=rows[i]
    if not groups or e['source']!=prior['source'] or e['peak_cs']-prior['peak_cs']>1000:groups.append([])
    groups[-1].append(i)
    prior=e
fixed=[g for g in groups if any(rows[i]['source']=='play' and rows[i]['method']=='visual_review' for i in g)]
rng=np.random.default_rng(714)
others=[g for g in groups if g not in fixed]
rng.shuffle(others)
hold=list(fixed)
for g in others:
    if sum(map(len,hold))>=100:break
    if len(g)<=25:hold.append(g)
test=np.array(sorted(sum(hold,[])))
train=np.setdiff1d(np.arange(N),test)
assert not set(rows[i]['clip'] for i in train)&set(rows[i]['clip'] for i in test)
split=dict(test=test.tolist(),groups=groups,train250=train[train<250].tolist(),train500=train.tolist(),frames=frames.tolist(),ids=[e['id'] for e in rows])
(dest/'split.json').write_text(json.dumps(split))
print({k:len(v) for k,v in split.items()})
print('test paired',valid[test,1].sum(),'groups',len(hold),'scenes',set(rows[i]['scenario'] for i in test))
np.savez(w/'gpu_input.npz',im=im,parts=parts,movement=movement,audio=audio,valid=valid)
