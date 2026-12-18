from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from avatar_index import annotate,out
def verify(labels,off,complete,expected):
    t=[dict(track_id=k,bbox=[1,1,5,5],segmentation_ref=None) for k in 'AB']
    obj=annotate(dict(tracks=t),dict(labels=labels,offscreen_bark=off,all_dogs_reviewed=complete))
    assert obj['scenario']==expected
    assert [a['track_id'] for a in obj['annotations']]==[k for k in 'AB' if labels.get(k)=='barking']
    assert all(q['loss_mask']==(q['state']!='unknown') for q in t)
verify({'A':'barking','B':'reaction_silent'},False,True,'Multi-entity')
verify({'A':'barking','B':'barking'},False,True,'Mixed-sound')
verify({'A':'silent','B':'silent'},True,True,'Off-screen')
verify({'A':'silent','B':'silent'},False,True,'no_bark')
verify({'A':'barking'},None,False,'unknown')
verify({'A':'barking'},True,False,'Mixed-sound')
seen=set()
for line in (out/'frames.jsonl').read_text().splitlines():
    r=json.loads(line)
    assert r['scenario']=='unknown' and not r['annotations'] and not r['reviewed']
    assert all(not t['loss_mask'] for t in r['tracks'])
    seen.add((r['event_id'],r['frame_number']))
assert len(seen)==18000
print('Passed scenario checks and round-trip readback')
