"""Score a known feature row set using our own full-data research weights."""
from pathlib import Path
import json,torch,numpy as np,sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from train960 import Predictor
out=root/'gpu960'
s=json.loads((out/'split.json').read_text())
ids=sys.argv[1:] or ['B059','B069','B021']
ix=[s['ids'].index(eid) for eid in ids]
with np.load(root/'work/gpu_input.npz') as f:
    x=[torch.from_numpy(f[k][ix]).cuda() for k in ('im','parts','movement','valid')]
    audio=torch.from_numpy(f['audio'][ix]).cuda()
with torch.no_grad():
    for n in (250,500):
        net=Predictor()
        net.load_state_dict(torch.load(out/f'motionfull{n}.pt',map_location='cpu',weights_only=True))
        net.cuda().eval()
        with torch.autocast('cuda',dtype=torch.float16):
            pred,scores=net(*x)
            reverse=net(*(v.flip(1) for v in x))[1].flip(1)
        assert torch.allclose(scores,reverse,atol=.01)
        assert torch.isfinite(scores).all()
        for j,eid in enumerate(ids):
            evidence={role:round(torch.corrcoef(torch.stack([audio[j],scores[j,k]]))[0,1].item(),4) for k,role in enumerate('AB') if x[3][j,k]}
            print(n,eid,'in-sample' if ix[j]<n else 'outside fit','audio alignment',evidence,'caller unknown')
