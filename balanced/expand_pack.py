from pathlib import Path
import numpy as np,json,wave
p=Path(__file__).resolve().parent
v=p/'work/expand';d=p/'expanded'
rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
assert len(rows)==1500 and rows[:500]==list(map(json.loads,(p/'barks_500.jsonl').read_text().splitlines()))
ix=json.loads((v/'selected.json').read_text())
with wave.open(str(v/'reel.wav')) as f:audio=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,640).astype('f')/32768
assert len(audio)==34670
target=10*np.log10(np.mean(audio**2,axis=1)+1e-10)
shards=d/'features';shards.mkdir(exist_ok=True)
for first in range(0,len(rows),50):
    z=50
    data=dict(pixels=np.zeros((z,2,12,5,64,64),'uint8'),motion=np.zeros((z,2,12,5,4),'f'),box_crop=np.zeros((z,2,12,7),'i'),masks=np.zeros((z,2,12,5,128,16),'uint8'),audio_db=np.empty((z,12),'f'),frame=np.empty((z,12),'i'),present=np.zeros((z,2),bool))
    for k in range(z):
        j=first+k;i=ix[j];e=rows[j]
        with np.load(v/f'crop{i}.npz') as f:
            start=int(f['first'])
            if j>=500:start+=e['clip_start']+12-round(e['peak_cs']/4)
            n=len(f['bounds'])
            data['box_crop'][k,:n]=f['bounds']
            assert e['clip_start']<=start and start+12<=e['clip_end']
            assert n==1+int('second_xyxy' in e)
        data['present'][k,:n]=True
        data['frame'][k]=np.arange(start,start+12)
        data['audio_db'][k]=target[start:start+12]
        with np.load(v/f'feature{i}.npz') as f:
            for key in ('motion','pixels','masks'):data[key][k,:n]=f[key]
        for q,key in enumerate(('box_xyxy','second_xyxy')[:n]):
            for idx,fr in enumerate(data['frame'][k]):
                if e['reel_first_frame']<=fr<e['reel_end_frame']:
                    assert list(data['box_crop'][k,q,idx,:4])==e[key][fr-e['reel_first_frame']]
    data['event']=[r['id'] for r in rows[first:first+z]]
    np.savez_compressed(shards/f'part{first//50:02}.npz',**data)
    if not first%250:print(first,flush=True)
test=json.loads((p/'gpu960/split.json').read_text())['test']
train=[];guard=[]
for i,e in enumerate(rows):
    if i in test:continue
    if any(rows[t]['source']==e['source'] and abs(e['peak_cs']-rows[t]['peak_cs'])<=1000 for t in test):guard.append(i)
    else:train.append(i)
splits={'test':test,'excluded_neighbors':guard,**{f'train{n}':[i for i in train if i<n] for n in [250,500,1500]}}
(d/'split.json').write_text(json.dumps(splits))
print({k:len(z) for k,z in splits.items()})
