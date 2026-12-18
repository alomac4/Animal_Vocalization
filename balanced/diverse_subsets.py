"""Alternative, matched-size review set emphasizing potential distractors."""
import json,collections
from pathlib import Path
d=Path(__file__).resolve().parent/'diverse'
events=list(map(json.loads,(d/'proposals.jsonl').read_text(encoding='utf8').splitlines()))
base=[e for e in events if e['balanced']]
chosen={e['id']:e for e in base}
def count():
    return sum(bool(e['similar_motion_pairs']) for e in chosen.values())
goal=round(.25*len(base))
while count()<goal:
    initial=count()
    for video in [1,2,9,10]:
        out=[e for e in chosen.values() if e['video']==video and e['status']=='model' and not e['similar_motion_pairs']]
        pool=[e for e in events if e['video']==video and e['id'] not in chosen and e['similar_motion_pairs']]
        if not pool or not out:continue
        drop=min(out,key=lambda e:e['rank'])
        def rank(e):
            near=sum(abs(r['peak']-e['peak'])<1500 for r in chosen.values() if r['video']==video)
            return e['rank']-.5*near
        take=max(pool,key=rank)
        del chosen[drop['id']]
        chosen[take['id']]=take
        if count()>=goal:break
    if count()==initial:break
assert collections.Counter(e['video'] for e in base)==collections.Counter(e['video'] for e in chosen.values())
assert all(e['id'] in chosen for e in base if e['status']=='visual')
(d/'motion_balanced.json').write_text(json.dumps(sorted(chosen),indent=2))
print('matched size',len(chosen),'nearby motion',count())
# Keep related recordings together for group holdouts. No data is approved for fitting here.
groups=collections.defaultdict(list)
for e in events:groups[e['location_group']].append(e['id'])
(d/'holdout_groups.json').write_text(json.dumps(groups,indent=2))

