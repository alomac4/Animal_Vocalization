from pathlib import Path
import numpy as np,json,collections,math
p=Path(__file__).resolve().parent
w=p/'work';v=w/'expand';d=p/'expanded';d.mkdir(exist_ok=True)
def get(name):return json.loads((v/(name+'.json')).read_text())
old=list(map(json.loads,(p/'barks_500.jsonl').read_text().splitlines()))
pool=get('pool')+get('extra')
metrics=get('similarity')
exclude=set();scenes={};labels={}
for key in ['first','middle','last','extra']:
    info=get('labels_'+key)
    offset=1465 if key=='extra' else 0
    exclude.update(k+offset for k in info['reject'])
    for a,b,c in info['groups']:
        for k in range(a,b+1):scenes[k+offset]=c
    for k,r in info['proposals'].items():labels[int(k)+offset]=r
assert len(scenes)==len(pool)
audio=np.memmap(w/'play.raw','<i2','r')
def signature(t):
    a=audio[(t-15)*160:(t+16)*160].astype('f').reshape(31,160)
    a=np.log1p(abs(np.fft.rfft(a))[:,3:44]).ravel()
    a-=a.mean()
    return (a/np.linalg.norm(a)).astype('f')
def bins(z):
    return [str(min(z['density'],5)) if z['density'] else 'unknown',z['view'][0],str(np.searchsorted([125,330],np.mean(z['sharpness']))),str(np.searchsorted([60,130],np.mean(z['size'])))]
quality={}
for k,e in enumerate(pool):
    if k in exclude or e['prior_reject']:continue
    z=metrics[k+500]
    if e['activity']<.8 or min(a[0] for a in z['coverage'])<4:continue
    if any(len(e[key])!=(e['end_cs']+3)//4-e['start_cs']//4 for key in ('caller','second')):continue
    quality[k]=e['audio_peak']+e['activity']+.15*min(a[1] for a in z['coverage'])/12+.08*min(z['size'])/120-.7*e['prior_reject']+3*(k in labels)
print('qualified',len(quality),'clean',sum(not pool[k]['prior_reject'] for k in quality),'motion',sum(bool(metrics[k+500]['parallel']) for k in quality))
prior=[e['peak_cs'] for e in old if e['source']=='play']
fps=np.array([signature(i) for i in prior]+[signature(e['peak_cs']) for e in pool])
matrix=fps@fps.T
selected=[];occupied=list(range(len(prior)));counts=collections.Counter()
specs={k:bins(metrics[k+500]) for k in quality}
def choose(subset,n):
    buckets=collections.defaultdict(list)
    for k in subset:buckets[tuple(specs[k])].append(k)
    for b in buckets.values():b.sort(key=lambda k:-quality[k])
    while len(selected)<n and buckets:
        def rank(key):
            return quality[buckets[key][0]]-.24*sum(math.log(1+counts[i,b]) for i,b in enumerate(key))
        key=max(buckets,key=rank)
        k=buckets[key].pop(0)
        if not buckets[key]:del buckets[key]
        if counts[scenes[k]]>=35:continue
        if matrix[len(prior)+k,occupied].max()>.963:continue
        if any(abs(pool[k]['peak_cs']-pool[h]['peak_cs'])<25 for h in selected):continue
        selected.append(k);occupied.append(len(prior)+k)
        counts[scenes[k]]+=1
        for i,b in enumerate(key):counts[i,b]+=1
choose([k for k in quality if metrics[k+500]['parallel'] and not pool[k]['prior_reject']],287)
print('initial matches',len(selected))
choose([k for k in quality if k not in selected],1000)
assert len(selected)==1000
selected.sort(key=lambda k:pool[k]['peak_cs'])
print('new prior X',sum(pool[k]['prior_reject'] for k in selected),'proposal rows',set(selected)&labels.keys())
ix=list(range(500))+[k+500 for k in selected]
print('parallel',sum(bool(metrics[k]['parallel']) for k in ix))
print('bins',[collections.Counter(bins(metrics[k])[i] for k in ix) for i in range(4)])
rows=list(old)
for j,k in enumerate(selected,501):
    e=pool[k];t=e['peak_cs'];l=e['start_cs'];h=e['end_cs']
    first=9670+(j-501)*25
    at=first+12-round(t/4)
    eid=f'B{j:03}'
    rows.append(dict(id=eid,source='play',scenario=scenes[k],peak_cs=t,start_cs=l,end_cs=h,start_sample=l*441,end_sample=h*441,method='visual_proposal' if k in labels else 'unknown',caller_status='visual_proposal' if k in labels else 'unresolved',other_callers='unknown',training_approved=False,region='body',track_id=eid+'-A',box_xyxy=[a[:4] for a in e['caller']],second_xyxy=[a[:4] for a in e['second']],clip=405+j-501,clip_start=first,clip_end=first+25,reel_first_frame=at+l//4,reel_end_frame=at+(h+3)//4,audio_peak=e['audio_peak'],prior_screen_reject=e['prior_reject'],proposal=labels.get(k)))
(d/'barks_1500.jsonl').write_bytes((p/'barks_500.jsonl').read_bytes()+''.join(json.dumps(e)+'\n' for e in rows[500:]).encode())
(v/'selected.json').write_text(json.dumps(ix))
with (d/'audit.jsonl').open('w') as f:
    for e,i in zip(rows,ix):f.write(json.dumps(dict(id=e['id'],**metrics[i],review_case=bool(metrics[i]['parallel']),silent_verified=False,origin_index=i))+'\n')
