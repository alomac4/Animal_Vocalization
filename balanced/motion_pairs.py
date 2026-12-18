from pathlib import Path
import json,numpy as np
v=Path(__file__).parent/'work/expand'
metrics=json.loads((v/'metrics.json').read_text())
for i,z in enumerate(metrics):
    z['parallel']=[]
    if z['distance'] is None or z['distance']>1:continue
    j=z['peak']
    with np.load(v/f'feature{i}.npz') as f:m=f['motion'][:,j-2:j+3]
    for a,name in [(1,'head'),(2,'muzzle'),(4,'neck')]:
        vel=m[:,:,a,:2]-m[:,:,0,:2]
        speeds=np.linalg.norm(vel,axis=2)
        ok=(m[:,:,a,3]>.002).all(0)&(speeds.min(0)>.25)&(speeds.min(0)>.2*speeds.max(0))
        sim=(vel[0]*vel[1]).sum(-1)/np.maximum(speeds.prod(0),1e-6)
        if (ok&(sim>.7)).sum()>=2:z['parallel'].append(name)
    # Also retain pairs with a correlated rise and fall in relative head speed.
    signal=m[:,:,1,2]
    if (m[:,:,1,3]>.005).all() and signal.std(1).min()>.15 and np.corrcoef(signal)[0,1]>.7:z['parallel'].append('head speed')
for group in (metrics[:500],metrics[500:]):
    print(len(group),sum(bool(z['parallel']) for z in group))
(v/'similarity.json').write_text(json.dumps(metrics))
