"""AVATAR-style frame index over the existing local dog clips. No media copies."""
import json,sys,collections
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent/'expanded'
out=d/'avatar'
out.mkdir(exist_ok=True)
def read(name):
    return [json.loads(z) for z in (d/name).read_text().splitlines()]
events=read('barks_1500.jsonl')
audit=read('audit.jsonl')
split=json.loads((d/'split.json').read_text())
slots={i:'test' for i in split['test']}
slots.update({i:'excluded_neighbor' for i in split['excluded_neighbors']})
slots.update({i:'train' for i in split['train1500']})
assert len(events)==len(audit)==len(slots)==1500
edits={}
if len(sys.argv)>1:
    for z in map(json.loads,Path(sys.argv[1]).read_text(encoding='utf-8-sig').splitlines()):
        if z['verified'] is not True:raise ValueError(z)
        key=z['event_id'],z['frame_number']
        if key in edits:raise ValueError('Duplicate review')
        edits[key]=z
def annotate(item,z):
    ids={t['track_id'] for t in item['tracks']}
    labels=z.get('labels',{})
    if set(labels)-ids:raise ValueError('Unknown track')
    for t in item['tracks']:
        state=labels.get(t['track_id'],'unknown')
        if state not in ['unknown','barking','silent','reaction_silent']:raise ValueError(state)
        t.update(state=state,loss_mask=state!='unknown')
    active=[t for t in item['tracks'] if t['state']=='barking']
    off=z.get('offscreen_bark')
    if off is not None and type(off)!=bool:raise ValueError('Invalid offscreen state')
    item.update(offscreen_bark=off,scenario='unknown',annotations=[],reviewed=bool(z))
    complete=z.get('all_dogs_reviewed') is True
    if complete and any(not t['loss_mask'] for t in item['tracks']):raise ValueError('Incomplete frame')
    if len(active)>1 or (active and off):item['scenario']='Mixed-sound'
    elif complete and off is not None:
        if off:item['scenario']='Off-screen'
        elif active:item['scenario']='Multi-entity' if len(ids)>1 else 'Single-sound'
        else:item['scenario']='no_bark'
    for t in active:
        item['annotations'].append(dict(track_id=t['track_id'],bbox=t['bbox'],segmentation_ref=t['segmentation_ref'],scenario=item['scenario'],audio_visual_category='dog barking'))
    return item
def build():
    result=collections.Counter()
    target=out/('reviewed_frames.jsonl' if len(sys.argv)>1 else 'frames.jsonl')
    tmp=target.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for shard in range(30):
            with np.load(d/'features'/f'part{shard:02}.npz',allow_pickle=False) as data:
                ids,fr,box,available,masks=[data[k] for k in ('event','frame','box_crop','present','masks')]
            for r,eid in enumerate(ids.tolist()):
                j=50*shard+r
                e=events[j]
                assert e['id']==audit[j]['id']==eid and not e['training_approved']
                start,end=e['reel_first_frame'],e['reel_end_frame']
                ix={int(n):k for k,n in enumerate(fr[r])}
                assert len(ix)==12
                for n in sorted(set(ix).union(range(start,end))):
                    assert e['clip_start']<=n<e['clip_end']
                    k=ix.get(n)
                    phase='before' if n<start else 'after' if n>=end else 'candidate'
                    tracks=[]
                    for a,key in enumerate(('box_xyxy','second_xyxy')):
                        if not available[r,a]:continue
                        ref=None
                        if k is not None:
                            x,y,u,v,cx,cy,side=box[r,a,k].tolist()
                            if masks[r,a,k,0].any():
                                ref=dict(file=f'../features/part{shard:02}.npz',index=[r,a,k,0],crop=[cx,cy,side])
                        else:x,y,u,v=e[key][n-start]
                        if phase=='candidate':assert [x,y,u,v]==e[key][n-start]
                        assert 0<=x<u<=640 and 0<=y<v<=360
                        tracks.append(dict(track_id=eid+'-'+'AB'[a],bbox=[x,y,u-x,v-y],region=e['region'],segmentation_ref=ref))
                    item=dict(video_id='clean',event_id=eid,frame_number=n,source=e['source'],clip=e['clip'],phase=phase,split=slots[j],similar_motion=audit[j]['review_case'],tracks=tracks)
                    obj=annotate(item,edits.pop((eid,n),{}))
                    result[phase]+=1
                    result['tracks']+=len(tracks)
                    result['known']+=sum(t['loss_mask'] for t in tracks)
                    result['frames']+=1
                    if eid=='B570' and n==start and len(sys.argv)==1:
                        (out/'example.json').write_text(json.dumps(obj,indent=2))
                    f.write(json.dumps(obj,separators=(',',':'))+'\n')
    if edits:raise ValueError('Reviews outside indexed frames')
    tmp.replace(target)
    print(result)
if __name__=='__main__':build()
