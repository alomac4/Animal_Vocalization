import json,collections,math
from pathlib import Path
root=Path(__file__).resolve().parent
w=root/'work'
groups=dict(g='gate',t='table',w='wall',p='wading pool',f='fence',h='handler',y='open yard',d='close play')
eligible=[]
for key,tags in json.loads((root/'choices.json').read_text()).items():
    items=json.loads((w/f'{key}.json').read_text())
    assert len(tags)==len(items)
    for j,(e,tag) in enumerate(zip(items,tags)):
        if tag=='x':continue
        e['scenario']=groups[tag]
        e['method']='sync_proposal'
        if key=='a' and (19<=j<=29 or j==130):
            if j in [19,23,24,25,26,27]:
                e['caller'],e['second']=e['second'],e['caller']
            if j in [21,22]:
                g=json.loads((w/('f%d.json'%e['peak_cs'])).read_text())[2]
                e['caller']=[min(z,key=lambda b:abs((b[0]+b[2])/2-275)) for z in g]
            e['method']='visual_review'
            for field in ['sync','contrast','margin']:e.pop(field)
            e['quality']=10
        size=min((u-x)*(v-y) for x,y,u,v,_ in e['caller'])
        e['priority']=e['quality']+.55*math.log(max(1,size)/5000)
        eligible.append(e)
counts=collections.Counter()
choice=[]
for e in sorted(eligible,key=lambda e:-e['priority']):
    if counts[e['scenario']]>=90:continue
    # Two reviewed bursts with inconclusive secondary callers. Keep the
    # other proposal in each burst without suppressing overlaps generally.
    if e['peak_cs'] in (1298744,1489160):continue
    counts[e['scenario']]+=1
    choice.append(e)
    if len(choice)==388:break
choice.sort(key=lambda e:e['peak_cs'])
print(len(choice),counts,collections.Counter(e['method'] for e in choice))
print([e['peak_cs'] for e in choice if e['method']=='visual_review'])
for e in choice:
    for k in ['priority','quality','rank']:e.pop(k)
(root/'play.json').write_text(json.dumps(choice))
