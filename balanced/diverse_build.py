"""Conservative AVATAR-style dog bark review set. All labels are proposals."""
from pathlib import Path
import json,collections,sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
P=Path(__file__).resolve().parent
W=P/'work/diverse'
D=P/'diverse'
D.mkdir(exist_ok=True)
LONG={1,2,9,10}
GROUP=['shelter','gravel_yard','gravel_yard','gravel_yard','pack','guard','park','field','fence','farm','forest']
SOURCES=json.loads((W/'sources.json').read_text(encoding='utf-8-sig'))
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def rows(p,items):
    with p.open('w',encoding='utf8') as f:
        for e in items:f.write(json.dumps(e,ensure_ascii=False,separators=(',',':'))+'\n')
def overlap(a,b):
    if not a or not b:return 0
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    j=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return j/max(area(a)+area(b)-j,1)
def box_tracks(e):
    return load(W/str(e['video'])/'tracks'/f"{e['peak']}.json")
def key(e):
    return e['video'],e['peak']
def indices(e):
    return range(15+(e['start']-e['peak'])//4,16+(e['end']-1-e['peak'])//4)
def validpair(v,tr,e):
    return any(all(v[n] and u[n] and overlap(v[n],u[n])<.36 and min(v[n][4],u[n][4])>.24
                   for n in indices(e)) for u in tr.values() if u is not v)

def gather():
    reviewed={}
    for path in sorted(W.glob('*_reviews.json')):
        for r in load(path):
            assert not set(r['callers'])&set(r['silent'])
            reviewed[key(r)]=r
    selected=[]
    summary=[]
    for i in range(11):
        folder=W/str(i)
        peaks=load(folder/'peaks.json')
        evidence=load(folder/'panns.json') if i!=5 else {}
        info=dict(video=i,file=Path(SOURCES[i]).name,group=GROUP[i],audio_peaks=len(peaks),
                  scanned=len(list((folder/'sync').glob('*.json'))),multi=0)
        summary.append(info)
        for r in peaks:
            t=r['peak']
            file=folder/'sync'/f'{t}.json'
            if not file.exists() or i==5:continue
            scores=load(file)
            obs=reviewed.get((i,t))
            if not scores or (i==0 and not obs):continue
            info['multi']+=1
            bark,dog,speech=evidence[str(t)]
            if not obs and (r['db'] < -30 or r['snr']<9 or r['activity']<.8 or r['peak_prob']<.42):continue
            if not obs and (bark<.025 or (speech>.55 and bark<.12)):continue
            e=dict(id=f'V{i:02}-{t:07}',video=i,location_group=GROUP[i],**r)
            tr=box_tracks(e)
            order=sorted(scores,key=lambda k:-scores[k][0])
            first=order[0]
            s,c,m,f=scores[first]
            gap=s-scores[order[1]][0]
            if obs and any(k not in tr or not validpair(tr[k],tr,e) for k in obs['callers']):
                print('review failed continuity',e['id'])
                continue
            strong=s>.25 and min(m,f)>-.2 and gap>.35 and c>.05 and r['score']>.36 and bark>=.08
            callers=obs['callers'] if obs else [first] if strong else []
            status=('visual' if callers else 'silent_only') if obs else ('model' if strong else 'unknown')
            if key(e) in REJECT:continue
            rank=(10 if obs else 2 if strong else 0)+r['score']+.1*min(2,gap)+.1*min(2,s)
            if i in LONG and not obs and r['score']<.26:continue
            e.update(audio_check=dict(bark=bark,dog=dog,speech=speech))
            rank+=bark-.25*speech
            stamps=load(folder/'clips'/f'{t}.json')
            if max(abs(stamps[n]-(t+4*(n-15))*.01) for n in indices(e))>.035:continue
            e.update(status=status,callers=callers,silent=obs['silent'] if obs else [],
                     note=obs['note'] if obs else '',sync=scores,rank=round(rank,5),
                     stable_tracks=order,training_approved=False,source_pts=stamps)
            selected.append(e)
    print('reviewed',len(reviewed),'before filters',len(selected))
    return selected,summary

def sample(pool):
    # Per-file quota only. Shared locations stay in one evaluation group.
    queues=collections.defaultdict(list)
    for e in sorted(pool,key=lambda x:(-x['rank'],key(x))):queues[e['video']].append(e)
    order=sorted(pool,key=lambda e:(-int(e['status'] in ('visual','silent_only')), -int(e['status']=='model'),
                                    queues[e['video']].index(e),-e['rank']))
    out=[]
    counts=collections.Counter()
    places=collections.Counter()
    fingerprints=np.zeros((len(order),576),np.float32)
    times=collections.defaultdict(list)
    for e in order:
        i,t=key(e)
        if counts[i]>=(1050 if i in LONG else 300) or len(out)>=3000: continue
        if e['status']!='visual' and any(abs(t-r['peak'])<12 or (abs(t-r['peak'])<30 and
               min(e['end'],r['end'])-max(e['start'],r['start'])>.7*min(e['end']-e['start'],r['end']-r['start']))
               for r in times[i]):continue
        v=np.load(W/str(i)/'sync'/f'{t}.npy')
        for u in (v[:336],v[336:]):
            u-=u.mean()
            u/=np.linalg.norm(u)+1e-8
        n=len(out)
        if n and np.max(fingerprints[:n]@v)>1.94: continue
        fingerprints[n]=v
        counts[i]+=1
        places[e['location_group']]+=1
        times[i].append(e)
        out.append(e)
    return sorted(out,key=key)


def identities(events):
    # Match local IDs only inside overlapping footage. No re-ID across cuts.
    prev=None
    serial=0
    for e in events:
        tracks=box_tracks(e)
        mapping={}
        if prev and prev['video']==e['video'] and e['peak']-prev['peak']<=100:
            delta=round((e['peak']-prev['peak'])/4)
            pairs=[]
            for k,v in tracks.items():
                for j,u in old.items():
                    sims=[overlap(x,y) for x,y in zip(v,u[delta:]) if x and y]
                    if len(sims)>=4 and np.median(sims)>.7:pairs.append((np.median(sims),k,j))
            for _,k,j in sorted(pairs,reverse=True):
                tid=prev['ids'][j]
                if k not in mapping and tid not in mapping.values():mapping[k]=tid
        for k in tracks:
            if k not in mapping:
                serial+=1
                mapping[k]=f"D{serial:06}"
        e['ids']=mapping
        prev=e
        old=tracks

def balance(events):
    # Keep a full catalogue, but limit long files to half of each chosen subset.
    chosen=set()
    for statuses,name in [({'visual'},'visual_balanced'),({'visual','model'},'balanced')]:
        candidates=sorted([r for r in events if r['status'] in statuses],key=lambda r:-r['rank'])
        budget=sum(r['video'] not in LONG for r in candidates)
        used=collections.Counter()
        ids=set()
        for e in candidates:
            i=e['video']
            if i in LONG and used[i]>=budget//4: continue
            ids.add(e['id'])
            used[i]+=1
        for e in events:e[name]=e['id'] in ids
        dump(D/(name+'.json'),sorted(ids))

def similar_motion(e,tracks):
    """Nearby moving candidates for manual inspection. Does not infer silence."""
    pairs=[]
    for k in e['callers']:
        a=tracks[k][15]
        for j in e['stable_tracks']:
            if j in e['callers']:continue
            b=tracks[j][15]
            gap=np.maximum(np.maximum(a[:2],b[:2])-np.minimum(a[2:4],b[2:4]),0)
            scale=np.mean([np.sqrt((z[2]-z[0])*(z[3]-z[1])) for z in (a,b)])
            if np.linalg.norm(gap)>.65*scale: continue
            boxes=[tracks[q][11:19] for q in (k,j)]
            if not all(all(v) for v in boxes):continue
            xy=np.array(boxes)[:,:,:4]
            vel=np.diff((xy[:,:,:2]+xy[:,:,2:])/2,axis=1)
            speed=np.linalg.norm(vel,axis=2)
            moving=speed.min(0)>1.5
            if moving.sum()<2:continue
            cosine=(vel[0]*vel[1]).sum(1)/(speed.prod(0)+1e-6)
            if cosine[moving].mean()>.55:
                pairs.append([k,j])
    return pairs


def export(events,summary):
    identities(events)
    balance(events)
    # All ranked examples can be sampled with an inverse-frequency weight.
    counts=collections.Counter(e['video'] for e in events)
    for j,e in enumerate(events):
        e.update(sampling_weight=round(1/counts[e['video']],9),reel_start=j*31,reel_end=(j+1)*31)
        e['similar_motion_pairs']=similar_motion(e,box_tracks(e))
        e['overlap_ids']=[z['id'] for z in events[max(0,j-10):j+11] if z is not e and z['video']==e['video']
                          and min(e['end'],z['end'])>max(e['start'],z['start'])]
    by_id={e['id']:e for e in events}
    def frames():
        for e in events:
            tracks=box_tracks(e)
            i,t=key(e)
            assert len(set(e['ids'].values()))==len(tracks)
            lo,hi=e['start'],e['end']
            overlaps=[by_id[k] for k in e['overlap_ids']]
            for n in range(31):
                cs=t+4*(n-15)
                phase='before' if cs+4<=lo else 'after' if cs>=hi else 'event'
                entries=[]
                for k,v in tracks.items():
                    b=v[n]
                    if not b:continue
                    state='unknown'
                    why=None
                    if phase=='event':
                        if k in e['callers']:
                            state='barking'
                            why=e['status']
                        elif k in e['silent']:
                            state='silent'
                            why='visual'
                        for other in overlaps:
                            if other['status']!='visual' or cs>=other['end'] or cs+4<=other['start']:continue
                            if e['ids'][k] in [other['ids'][q] for q in other['callers']]:
                                state,why='barking','visual_overlap'
                    elif lo-24<=cs and phase=='before' and e['quiet_before']:
                        state='silent'
                        why='quiet_audio'
                    entries.append(dict(track_id=e['ids'][k],local=k,bbox=b[:4],score=b[4],
                                        state=state,evidence=why,loss_mask=False))
                if phase=='event':assert len(entries)>=2
                yield dict(event_id=e['id'],frame=e['reel_start']+n,source_pts=e['source_pts'][n],
                           phase=phase,tracks=entries)
    rows(D/'frames.jsonl',frames())
    rows(D/'events.jsonl',events)
    rows(D/'visual.jsonl',[e for e in events if e['status']=='visual'])
    rows(D/'proposals.jsonl',[e for e in events if e['callers']])
    dump(D/'motion_review.json',[e['id'] for e in events if e['similar_motion_pairs']])
    for info in summary:
        subset=[e for e in events if e['video']==info['video']]
        info.update(catalogue=len(subset),**{k:sum(e['status']==k for e in subset)
                    for k in ('visual','model','silent_only','unknown')},
                    quiet_before=sum(e['quiet_before'] for e in subset),
                    balanced=sum(e['balanced'] for e in subset))
        print(info['video'],info['multi'],len(subset),info['visual'],info['model'],info['balanced'])
    dump(D/'coverage.json',summary)
    print(len(events),collections.Counter(e['status'] for e in events))

REJECT={(10,1349707),(10,1399726),(10,1340112),(10,917605)}
if __name__=='__main__':
    pool,summary=gather()
    export(sample(pool),summary)

