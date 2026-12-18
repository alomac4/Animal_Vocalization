"""Build opt-in AI review sets. No human labels or automatic training."""
from pathlib import Path
from collections import Counter
import wave, json, random
import numpy as np
import cv2

root=Path(__file__).parent
cache=root/'cache'
sources={
'v1':('Barking compilation','14da30e98f9e4407e8419ba7644438c0e26e97e8efc588a9ef8e459c9ae8cc15',0),
'v2':('Few dogs - barking only','0ffca08800c419c3bda6037b812a719e413f77989e65a0464c6cc645d09680df',0),
'yard':('Dogs playing outside','ef4d869f0bf8c86493f28f0777a4f6d2d9b3d5890aa98839b43ee22865c89c46',0),
'room':('Dog bark smoke','4859bd4f74df764886868360acdff0da55dad7993fd4d3827d0a00332828b06e',0),
'pool':('Doggy Daycare TV','1e0e600e65c6b2fd8fb506437f4d6fdaf3bb3e9a912c77c27491e8fdaca8fc80',8950)}
data={k:dict(np.load(cache/f'events{k[1]}.npz')) for k in ('v1','v2')}
audio={}
for k in data:
    with wave.open(str(cache/f'a{k[1]}.wav')) as f:
        audio[k]=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')

def mark(dog,desc,x,y):
    return dict(dog_id=dog,description=desc,x=x/100,y=y/100)

def event(k,t,marks,multi=True,overlap='unknown',score=None):
    sample=round(t*44100)
    return dict(id=f'{k}-{sample}',source=k,peak_s=t,peak_sample=sample,
        start_sample=sample-2646,end_sample=sample+5292,markers=marks,
        multi_dog_scene=multi,overlap=overlap,peak_score=score,
        source_status='proposed' if marks else 'unknown',label_source='ai_review')

pool=[]
for k,j,d,desc,x,y,multi in json.loads((root/'anchors.json').read_text()):
    i=int(data[k]['idx'][j])
    p=float(data[k]['peak'][i])
    clip=audio[k][i*160-1120:i*160+2080]
    if len(clip)!=3200: continue
    norm=np.linalg.norm(clip)
    rank=p+.12*float(data[k]['activity'][i])+.07*np.log10(1+norm/10000)
    if d in ('fence','path','floor','hand','robot','broom','gate','mesh'): rank-=.09
    e=event(k,i/100,[mark(d,desc,x,y)],multi,score=round(p,4))
    pool.append((rank+multi,e,clip/(norm+1e-6)))

# Reject near-identical audio even with a small peak shift.
pool.sort(key=lambda r:-r[0])
waves=np.stack([r[2] for r in pool])
kept=[]
for i,(_,e,clip) in enumerate(pool):
    if any(abs(e['peak_s']-p['peak_s'])<.17 and e['source']==p['source'] for p in kept): continue
    if i and cv2.matchTemplate(np.pad(waves[:i],((0,0),(320,320))),clip[None],cv2.TM_CCORR_NORMED).max()>.92: continue
    kept.append(e)
print('After screening',len(kept))
extras=[]
def add(k,d,desc,points):
    for t,x,y in points:
        extras.append(event(k,t,[mark(d,desc,x,y)]))
add('room','gray','Gray and white dog with red collar',[
(.49,44,30),(1.94,40,43),(2.16,50,42),(2.54,70,30),(3.61,66,61),
(3.98,45,43),(4.46,51,60),(5.16,55,64),(5.78,54,76),(6.3,54,64),
(7.28,51,59),(8.78,56,44),(9.18,63,42),(9.58,64,40)])
add('yard','white','White dog with upright ears',[(6,68,40),(64.3,57,43),(72.04,57,47)])
add('yard','bib','Long-haired black dog with white bib',[(7.26,65,49),(7.46,65,49),(69.58,58,53),(70.34,57,47),(71,54,54)])
add('pool','swimmer','Light dog swimming toward camera',[(8952.20,31,76),(8952.39,29,73),(8953.07,22,85)])
extras.append(event('yard',70.62,[mark('bib','Black dog with white bib',56,50),
    mark('white','White dog with upright ears',64,42)],overlap='possible'))
extra_review=[event('pool',t,[],overlap='possible' if t>=9216.9 else 'unknown') for t in
    [9210.27,9210.87,9211.41,9211.93,9212.51,9213.02,9213.6,9214.15,9216.9,9217.13,9217.66,9218.65]]
extra_review += [event('v1',data['v1']['idx'][j].item()/100,[],overlap='possible') for j in [344,346,356,358,359]]
chosen=extras+kept[:500-len(extras)]
assert len(chosen)==len({e['id'] for e in chosen})==500
# Pair adjacent items per dog, randomize which half gets each member.
rng=random.Random(250500)
chosen.sort(key=lambda e:(e['source'],e['markers'][0]['dog_id'],e['peak_s']))
small,rest=[],[]
for a,b in zip(chosen[::2],chosen[1::2]):
    if b['overlap']=='possible' or (a['overlap']!='possible' and rng.randrange(2)): a,b=b,a
    small.append(a)
    rest.append(b)
for seq in (small,rest):
    rng.shuffle(seq)
    seq.sort(key=lambda e:(e['overlap']!='possible',not e['multi_dog_scene']))
full=small+rest
for e in full+extra_review:
    e['subset']=250 if e in small else 500 if e in rest else None
    e['preview_s']=round(e['peak_s']-sources[e['source']][2],3)
    assert e['start_sample']>=0
for n,rows in [(250,small),(500,full),('unknown',extra_review)]:
    print(n,Counter(r['source'] for r in rows),sum(r['multi_dog_scene'] for r in rows))
    (root/f'barks_{n}.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rows),encoding='utf8')
(root/'sources.json').write_text(json.dumps({k:dict(title=v[0],sha256=v[1],preview_offset_s=v[2],sample_rate=44100) for k,v in sources.items()},indent=2))
(root/'review.js').write_text('const rows='+json.dumps(full+extra_review)+';\nconst sources='+json.dumps(sources)+';\n')
