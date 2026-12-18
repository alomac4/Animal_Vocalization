from pathlib import Path
import csv,json,numpy as np,collections
p=Path(__file__).resolve().parent
d=p.parent/'test_video'
with (d/'track_audit.csv').open() as f:tracks={r['key']:r for r in csv.DictReader(f)}
with (d/'gated_scores.csv').open() as f:passed={round(float(e['seconds'])*100):e for e in csv.DictReader(f) if e['event']}
data=[]
for name in ['250','500']:
    for sub in ['test960','dense']:
        w=p/'work'/sub
        audit=json.loads((w/f'audit{name}.json').read_text())
        for e in json.loads((w/'curves.json').read_text()):
            t=e['peak']
            if t not in passed:continue
            j=passed[t]['event']
            ts=(round(t/4)+np.arange(-6,6))*4+2
            weights=np.exp(-.5*((ts-t)/10)**2)
            for z in passed:
                if z!=t:weights[np.abs(ts-z)<np.abs(ts-t)]*=.08
            weights/=weights.sum()
            for role in e['tracks']:
                s=tracks[j+role]
                row=dict(key=j+role,model=name,peak=t,action=s['result'+name])
                for mode,y in audit[str(t)+role].items():
                    cov=np.cov(np.array([e['audio'],y]),aweights=weights)
                    row[mode]=float(cov[0,1]/max(1e-7,np.sqrt(cov[0,0]*cov[1,1])))
                assert abs(row['baseline']-float(s['sync'+name]))<.002
                data.append(row)
    groups=collections.defaultdict(list)
    for r in data:
        if r['model']==name:groups[r['peak']].append(r)
    multi=[g for g in groups.values() if len(g)>1]
    def top(g,k):return max(g,key=lambda r:r[k])
    print(name,len(multi),collections.Counter(top(g,'baseline')['action'] for g in multi))
    for k in list(data[0])[5:]:
        print(k,sum(top(g,k)!=top(g,'baseline') for g in multi),sum(top(g,k)!=top(g,'baseline') and top(g,'baseline')['action']=='selected' for g in multi))
with (d/'sensitivity.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
