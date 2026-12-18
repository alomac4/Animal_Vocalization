from pathlib import Path
import torch,numpy as np,sys,json,csv,collections
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from isolated_train import Isolated,normalized
torch.set_num_threads(2)
d=p/'expanded';v=p/'work/expand'
external=json.loads((v/'external.json').read_text())
groups=collections.defaultdict(list)
for i,e in enumerate(external):groups[e['peak']].append(i)
data=[]
for e in external:
    with np.load(v/('feature%d.npz'%e['idx'])) as f:
        data.append((f['pixels'][0],f['motion'][0]))
x,m=[torch.from_numpy(np.array(z)).cuda() for z in zip(*data)]
y=normalized(torch.tensor([e['audio'] for e in external],device='cuda'))
summary={}
out=[dict(seconds=e['peak']/100,track=e['role']) for e in external]
with torch.inference_mode():
    for n in (250,500,1500):
        estimates=[];curves=[]
        for seed in [731,732,733]:
            model=Isolated()
            model.load_state_dict(torch.load(d/f'pilot/full/isolated{n}_{seed}.pt',map_location='cpu',weights_only=True))
            model.cuda().eval()
            signals=model(x,m)
            assert torch.allclose(signals,model(x.flip(0),m.flip(0)).flip(0),atol=1e-4)
            assert torch.isfinite(signals).all()
            estimates.append((normalized(signals)*y).mean(1).cpu().numpy())
            curves.append(np.array([float((normalized(torch.logsumexp(signals[ix]*3,0)/3)*y[ix[0]]).mean()) for ix in groups.values()]))
        scores=np.array(estimates)
        shown=collections.Counter()
        for i,r in enumerate(out):
            # A weak match requires repeatable alignment plus visible evidence.
            present=x[i,4:9].flatten(2).amax(2)>0
            ready=bool((present[:,2]|present[:,3]).sum()>=3 and present[:,1].sum()>=3 and m[i,4:9,1,2].amax()>.45)
            value=float(scores[:,i].mean())
            match=ready and value>.48 and int((scores[:,i]>.3).sum())>=2
            r['face_evidence']=ready
            r[f'score_{n}']=round(value,4)
            r[f'candidate_{n}']='possible' if match else 'unknown'
            if match:shown[r['seconds']]+=1
        summary[n]=dict(windows=len(groups),tracks=len(out),timing=float(np.mean(curves)),candidate_windows=len(shown),multiple_candidates=sum(s>1 for s in shown.values()))
print(summary)
(d/'external.json').write_text(json.dumps(summary,indent=2))
with (d/'external_tracks.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]))
    writer.writeheader();writer.writerows(out)
