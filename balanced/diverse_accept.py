"""Apply explicitly reviewed interval decisions to a separate training index.

No labels are approved by default. This command is opt-in and never edits proposals.
"""
import argparse,json
from pathlib import Path

D=Path(__file__).resolve().parent/'diverse'

OVERLAP=.6  # share of the smaller box covered by a caller box


def covered(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0:return 0.
    small=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
    return w*h/max(1,small)


def apply(events,frames,edits):
    by_id={e['id']:e for e in events}
    if len(set(r['id'] for r in edits))!=len(edits):raise ValueError('Repeated event')
    lookup={}
    for r in edits:
        e=by_id[r['id']]
        if e['ids']!=r['ids']:raise ValueError('Stale tracks')
        labels=r['labels']
        if set(labels)-set(e['ids']) or set(labels.values())-{'barking','silent','unknown'}:
            raise ValueError('Invalid track annotation')
        same=r.get('same',[])
        keys=[k for g in same for k in g]
        if len(set(keys))!=len(keys) or set(keys)-set(e['ids']) or any(len(g)<2 for g in same):
            raise ValueError('Invalid joined dogs')
        if any(len({labels.get(k) for k in g})>1 for g in same):
            raise ValueError('Joined boxes need one label')
        mode=r['outcome']
        if mode in ('unresolved','reject'):continue
        if mode not in ('offscreen','unboxed','visible','mixed','no_bark'):raise ValueError('Invalid outcome')
        if ('barking' in labels.values())!=(mode in ('visible','mixed')):
            raise ValueError('Caller does not match audio annotation')
        if not (type(r['first'])==type(r['last'])==int and 1<=r['first']<=r['last']<=31):
            raise ValueError('Invalid interval')
        lookup[r['id']]=r
    picked=[]
    for f in frames:
        r=lookup.get(f['event_id'])
        if not r:continue
        n=f['frame']-by_id[r['id']]['reel_start']+1
        if r['first']<=n<=r['last']:picked.append(f)
    # Barking claims per source frame. Clips overlap in source time, so one bark can sit
    # inside another reviewed clip's interval; a dog that barks there is never silent.
    claims={}
    for f in picked:
        r=lookup[f['event_id']]
        for b in f['tracks']:
            if r['labels'].get(b['local'])=='barking':
                claims.setdefault((by_id[r['id']]['video'],round(f['source_pts'],3)),[]).append(b)
    out=[]
    for f in picked:
        r=lookup[f['event_id']];e=by_id[r['id']]
        labels,same=r['labels'],r.get('same',[])
        tr=f['tracks']
        present={b['local'] for b in tr}
        group=lambda k:next((tuple(g) for g in same if k in g),(k,))
        callers={group(k) for k,s in labels.items() if s=='barking'}
        if any(not set(g)&present for g in callers):raise ValueError('Missing caller in '+r['id'])
        if len({group(k) for k in present})<(1 if r['outcome']=='unboxed' else 2):
            raise ValueError('Missing second dog in '+r['id'])
        mine=[b for b in tr if labels.get(b['local'])=='barking']
        other=claims.get((e['video'],round(f['source_pts'],3)),[])
        for b in tr:
            state=labels.get(b['local'],'unknown')
            if state=='silent' and (any(covered(b['bbox'],c['bbox'])>OVERLAP for c in mine) or
                                    any(c['track_id']==b['track_id'] or covered(b['bbox'],c['bbox'])>OVERLAP for c in other)):
                # Too entangled with a barking dog to be a reliable silent example.
                state='unknown'
            b.update(state=state,evidence='user_review' if state!='unknown' else None,loss_mask=state!='unknown')
        f.update(phase='reviewed',outcome=r['outcome'],location_group=e['location_group'],video=e['video'],same_dog=same)
        out.append(f)
    if len(out)!=sum(r['last']-r['first']+1 for r in lookup.values()):raise ValueError('Missing frame')
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('edits',type=Path)
    parser.add_argument('--output',type=Path,default=D/'user_reviewed.jsonl')
    a=parser.parse_args()
    with (D/'events.jsonl').open(encoding='utf8') as f:events=list(map(json.loads,f))
    with (D/'frames.jsonl').open(encoding='utf8') as f:
        rows=apply(events,map(json.loads,f),json.loads(a.edits.read_text(encoding='utf-8-sig')))
    with a.output.open('x',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    print('Reviewed frames',len(rows))

