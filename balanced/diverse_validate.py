"""Audit the deliverable, including image/annotation alignment throughout the reel."""
from pathlib import Path
import json,collections,cv2,numpy as np
p=Path(__file__).resolve().parent
d=p/'diverse'
w=p/'work/diverse'
def read(name):return json.loads((d/name).read_text(encoding='utf8'))
def lines(name):
    with (d/name).open(encoding='utf8') as f:
        for l in f: yield json.loads(l)
events=list(lines('events.jsonl'))
assert len({e['id'] for e in events})==len(events)
assert sum(r['catalogue'] for r in read('coverage.json'))==len(events)
review=list(lines('visual.jsonl'))
assert {e['id'] for e in review}==set(read('preview_index.json'))
assert len(list(lines('proposals.jsonl')))==sum(bool(e['callers']) for e in events)
for sub in ['balanced','visual_balanced']:
    ids=set(read(sub+'.json'))
    assert ids=={e['id'] for e in events if e[sub]}
    assert all(e['callers'] for e in events if e[sub])
    assert sum(e['video'] in (1,2,9,10) for e in events if e[sub])<=len(ids)/2
hist=collections.Counter()
seq=lines('frames.jsonl')
for i,e in enumerate(events):
    assert not e['training_approved'] and e['video']!=5
    assert e['reel_start']==31*i and e['reel_end']==31*(i+1)
    assert e['start']<=e['peak']<e['end']
    assert len(e['stable_tracks'])>=2 and len(set(e['ids'].values()))==len(e['ids'])
    counts=collections.Counter()
    for n in range(31):
        r=next(seq)
        assert r['event_id']==e['id'] and r['frame']==i*31+n
        counts[r['phase']]+=1
        boxes={t['local']:t for t in r['tracks']}
        if r['phase']=='event':
            assert len(boxes)>=2
            assert all(k in boxes for k in e['stable_tracks'])
            for k in e['callers']:assert boxes[k]['state']=='barking'
        for k,t in boxes.items():
            assert not t['loss_mask'] and t['track_id']==e['ids'][k]
            x,y,u,v=t['bbox']
            assert 0<=x<u<=640 and 0<=y<v<=360
            if t['state']=='barking':assert r['phase']=='event'
            if t['state']=='silent' and r['phase']=='before':assert e['quiet_before']
            hist[t['evidence'] or 'unknown']+=1
    assert counts['before']>=6 and counts['event']>0
assert next(seq,None) is None
cv2.setNumThreads(1)
cap=cv2.VideoCapture(str(d/'clips.mp4'))
assert int(cap.get(7))==len(events)*31 and cap.get(5)==25
diff=[]
for j in np.linspace(0,len(events)-1,15).astype(int):
    e=events[j]
    cap.set(1,e['reel_start']+15)
    image=cap.read()[1]
    raw=cv2.VideoCapture(str(w/str(e['video'])/'clips'/f"{e['peak']}.avi"))
    raw.set(1,15)
    other=raw.read()[1]
    raw.release()
    diff.append(float(cv2.absdiff(image,other).mean()))
cap.release()
assert max(diff)<10,diff
report=dict(events=len(events),visual=len(review),frames=len(events)*31,
            state_evidence=hist,visual_agreement=sum(e['stable_tracks'][0] in e['callers'] for e in review),
            similar_motion=len(read('motion_review.json')),balanced=len(read('balanced.json')),
            overlapping=sum(bool(e['overlap_ids']) for e in events),
            quiet_before=sum(e['quiet_before'] for e in events),
            tested_frames=len(diff),max_mean_pixel_error=round(max(diff),2))
print(report)
(d/'audit.json').write_text(json.dumps(report,indent=2))

