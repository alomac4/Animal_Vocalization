from pathlib import Path
import numpy as np,json,collections
p=Path(__file__).resolve().parent
d=p/'expanded';v=p/'work/expand'
rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
audit=list(map(json.loads,(d/'audit.jsonl').read_text().splitlines()))
s=json.loads((d/'split.json').read_text())
old=json.loads((p/'gpu960/split.json').read_text())
t=s['test']
assert t==old['test']
groups=[[t.index(i) for i in g] for g in old['groups'] if g[0] in t]
assert sorted(sum(groups,[]))==list(range(103))
rng=np.random.default_rng(1643)
weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),10000)
def estimate(x):
    y=(weights@np.array([x[g].sum() for g in groups]))/(weights@np.array(list(map(len,groups))))
    return np.round([np.mean(x),*np.percentile(y,[2.5,97.5])],5).tolist()
test=[rows[i] for i in t]
visual=[i for i,e in enumerate(test) if e['method']=='visual_review' and e['source']=='play']
assert len(visual)==12
summary={}
runs=json.loads((d/'pilot/runs.json').read_text())
curves={}
for size in (250,500,1500):
    outputs=[np.load(d/f'pilot/eval{size}_{seed}.npz') for seed in (731,732,733)]
    assert all(f['test'].tolist()==t for f in outputs)
    sync=np.mean([f['sync'] for f in outputs],0)
    curves[size]=np.mean([f['corr'] for f in outputs],0)
    summary[str(size)]=dict(train=len(s[f'train{size}']),timing=estimate(curves[size]),agreement_12=int((sync[visual,0]>sync[visual,1]).sum()),template=next(r['template'] for r in runs if r['size']==size))
for a,b in [(250,500),(500,1500),(250,1500)]:summary[f'gain_{a}_{b}']=estimate(curves[b]-curves[a])
print(summary)
(d/'results.json').write_text(json.dumps(summary,indent=2))
reviews={}
for name in ('oldcheck','review0','review5','review10'):
    for eid,info in json.loads((v/f'{name}.json').read_text(encoding='utf-8-sig')).items():
        reviews.setdefault(eid,[]).append(dict(**info,verified=False))
for e in rows[500:]:
    if e.get('proposal'):reviews.setdefault(e['id'],[]).append(dict(A='barking' if 'A' in e['proposal'] else 'unknown',B='barking' if 'B' in e['proposal'] else 'unknown',verified=False,reason='Motion strip review only.'))
(d/'visual_notes.json').write_text(json.dumps(reviews,indent=1))
coverage={}
for e,m in zip(rows,audit):
    assert e['id']==m['id'] and not e['training_approved']
    if e['source']=='play':
        assert e['reel_end_frame']-e['reel_first_frame']==len(e['second_xyxy'])==len(e['box_xyxy'])
    if m['origin_index']>=500:
        gg=json.loads((p/'work'/('f%d.json'%e['peak_cs'])).read_text())[2]
        for a,b,q in zip(e['box_xyxy'],e['second_xyxy'],gg):
            approved=[z[:4] for z in q if z[4]>=.36]
            assert a!=b and a in approved and b in approved
for n in [250,500,1500]:
    rr=audit[:n]
    coverage[str(n)]=dict(pairs=sum(bool(m['review_case']) for m in rr),density=collections.Counter(str(min(m['density'],5)) if m['density'] else 'unknown' for m in rr),view=collections.Counter(m['view'][0] for m in rr),quality=collections.Counter(['soft','mid','sharp'][np.searchsorted([125,330],np.mean(m['sharpness']))] for m in rr),region_frames=np.sum([r for m in rr for r in m['coverage']],axis=0).tolist(),track_frames=sum(len(m['coverage'])*12 for m in rr))
(d/'coverage.json').write_text(json.dumps(coverage,indent=2))
print(coverage['1500'])
